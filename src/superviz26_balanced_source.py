"""Rebuild a bounded development candidate ledger from two pinned MySQL source members.

Labels here are publisher annotations, pending SQL-only adjudication. Source SQL
and the benign operation templates are inert text; neither is executed.
"""
import csv
from collections import Counter, defaultdict
from hashlib import sha256
import heapq
import json
import os
from pathlib import Path
import tempfile

from superviz_fresh_controls import SIZE, TAIL_SHA256, member_rows


ROOT = Path(__file__).resolve().parents[1]
POOL = ROOT / ".local/superviz26_balanced/source.jsonl"
REPORT = ROOT / "results/mysql_superviz_balanced/source.json"
PREVIOUS_BUNDLE = ROOT / ".local/mysql_sql_only_v2/bundle.jsonl"
METADATA = ROOT / ".local/mysql_template_context"
ARCHIVE_PIN = ROOT / "results/mysql_grouped_split/historical_conflicts.json"
DOMAINS = ("OurAirports", "sakila")
TECHNIQUES = frozenset({"boolean", "error", "inline", "stacked", "time", "union"})
TEMPLATE_COMMIT = "1c43a5367a280865a4bb796da3d6961ab456071d"
TEMPLATE_BLOBS = {
    "OurAirports": {
        "delete": "991c7cfecb51f983269072f1cf4cb2d467c08a38c1e67faf830e181df0d5258b",
        "insert": "d18862866b708ef8557cc79184c1ab001f8bf8ad0198f861171eff8a658bec35",
        "select": "c554de4b134bc3180bf9a85bf518b26dc7d7831099fd0b6f6e0859d1aff6168f",
        "update": "735e982e3bfe90c8a9a705a1a3cf2807c26e5728172ba07abc62ca794e35220c",
    }, "sakila": {
        "delete": "71a60b3d3830a028c744b064508af00a670a8c4d05507f9e08df7c248d06dfbc",
        "insert": "5cef371f71734a70c6955b8ea3d962f8e00ba0eac57d8237c9f82060b4693ba6",
        "select": "4ff6c4a49b8105d41068e7f23c9796e6ab89543b9aa070fb78d979d4f6a43655",
        "update": "26a51f9be0ef8f6f936546254bc3f21b332f50f99b9ec32067738b02f6d17673",
    },
}
PER_OPERATION_LABEL = 400
FIELDS = ("full_query", "label", "statement_type", "query_template_id", "attack_id", "attack_technique", "split")


def digest(text):
    return sha256(text.encode("utf-8")).hexdigest()


def file_digest(path):
    with path.open("rb") as stream:
        fingerprint = sha256()
        for data in iter(lambda: stream.read(1024 * 1024), b""):
            fingerprint.update(data)
    return fingerprint.hexdigest()


def templates():
    combined, checksums = {}, {}
    for domain in DOMAINS:
        for operation, expected in TEMPLATE_BLOBS[domain].items():
            name = f"data/datasets/{domain}/queries/{operation}.csv"
            path = METADATA / name
            checksum = sha256(path.read_bytes()).hexdigest()
            if checksum != expected:
                raise ValueError("Operation template file differs from source pin")
            checksums[name] = checksum
            with path.open(encoding="utf-8-sig", newline="") as stream:
                for row in csv.DictReader(stream):
                    key = (domain, row["ID"])
                    if combined.setdefault(key, row["template"]) != row["template"]:
                        raise ValueError("Ambiguous operation definition")
    return combined, checksums


def previous_template_check(configured, path=PREVIOUS_BUNDLE):
    """Provenance comparison only. The optional past release does not select candidates."""
    if not path.is_file():
        return {"available": False}
    components, publisher_keys, membership = defaultdict(set), set(), []
    with path.open(encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            if row["source"] != "superviz26":
                continue
            info = row["evidence"]
            key = info["domain"], info["operation"].rsplit(":", 1)[-1]
            if digest(configured[key]) != info["template_sha256"]:
                raise ValueError("Trusted operation differs from earlier verified development release")
            components[info["archived_component"]].add(info["operation"])
            publisher_keys.add(key)
            membership.append((row["sql_sha256"], row["sql_class"], info["template_sha256"]))
    if len(membership) != 1103:
        raise ValueError("Incorrect comparison release for template verification")
    return {
        "available": True, "population": "previous 1103 verified development rows only",
        "matched_row_templates": len(membership), "distinct_publisher_domain_template_ids": len(publisher_keys),
        "prior_archived_components": len(components),
        "prior_registry_operation_ids": len(set().union(*components.values())),
        "prior_components_by_number_of_registry_operation_ids": dict(sorted(Counter(map(len, components.values())).items())),
        "sorted_sql_label_template_sha256": digest(json.dumps(sorted(membership), separators=(",", ":"))),
    }


def eligible(label, technique, statement, campaign):
    if statement in {"admin", "internal"}:
        return False
    if label == "1":
        return technique in TECHNIQUES and bool(campaign)
    return label == "0" and not technique and not campaign


def scans():
    pins = json.loads(ARCHIVE_PIN.read_bytes())
    for domain in DOMAINS:
        with member_rows(domain, "full") as (reader, member):
            pinned = pins["members"][member.filename]
            if f"{member.CRC:08x}" != pinned["crc32"] or member.file_size != pinned["uncompressed_bytes"]:
                raise ValueError("Unexpected source member")
            ix = [reader.fieldnames.index(key) for key in FIELDS]
            totals = Counter()
            def rows():
                for source_row, raw in enumerate(reader.reader):
                    values = tuple(raw[i] for i in ix)
                    totals[values[1]] += 1
                    yield source_row, values
            yield domain, member.filename, rows()
            if dict(totals) != pinned["rows_by_label"]:
                raise ValueError("Incomplete source scan")


class Bucket:
    """Keep distinct SQL with the lowest SHA-256 rank, independent of source multiplicity."""
    def __init__(self):
        self.samples, self.heap = {}, []

    def consider(self, sql, make):
        if sql in self.samples:
            return
        sha = digest(sql)
        score = int(sha, 16)
        if len(self.heap) >= PER_OPERATION_LABEL:
            if score >= -self.heap[0][0]:
                return
            _, old = heapq.heappop(self.heap)
            del self.samples[old]
        self.samples[sql] = make(sha)
        heapq.heappush(self.heap, (-score, sql))


def acquire():
    configured, template_hashes = templates()
    buckets = defaultdict(Bucket)
    members = {}
    campaigns_per_template = {d: defaultdict(set) for d in DOMAINS}
    for domain, member, rows in scans():
        counts = Counter()
        for number, (sql, label, statement, tid, campaign, technique, split) in rows:
            counts["source_rows"] += 1
            if not eligible(label, technique, statement, campaign):
                counts["outside_declared_types"] += 1
                continue
            if campaign:
                campaigns_per_template[domain][campaign].add(tid)
            if (domain, tid) not in configured or not sql.strip() or "\0" in sql:
                counts["missing_template_or_text"] += 1
                continue
            counts["eligible_" + label] += 1
            bucket = buckets[domain, tid, label]
            bucket.consider(sql, lambda key: {
                "source_id": f"sv26:{domain}:{number}", "domain": domain, "source_row": number, "member": member,
                "sql_text": sql, "sql_sha256": key, "source_label": "sqli" if label == "1" else "legit",
                "template_id": tid, "template_sql": configured[domain, tid],
                "campaign_id": campaign, "source_technique": technique, "statement_type": statement,
                "publisher_split": split,
            })
        members[member] = dict(counts)
        print("Candidate scan:", domain, counts["source_rows"], flush=True)

    selected, conflicts = {}, set()
    for bucket in buckets.values():
        for sql, row in bucket.samples.items():
            if sql in selected:
                conflicts.add(sql)
            else:
                selected[sql] = row
    # Full second pass catches opposite labels or cross-operation/insider
    # collisions even when the conflicting occurrence never entered a bucket.
    # Capture every contributing campaign, not just the first source row.
    campaigns, multiplicities = defaultdict(set), Counter()
    for domain, member, rows in scans():
        for _, (sql, label, statement, tid, campaign, technique, _) in rows:
            r = selected.get(sql)
            if r is None:
                continue
            if (r["domain"] != domain or r["template_id"] != tid
                    or (r["source_label"] == "sqli") != (label == "1")
                    or not eligible(label, technique, statement, campaign)):
                conflicts.add(sql)
            if campaign:
                campaigns[sql].add(campaign)
            multiplicities[sql] += 1
        print("Conflict scan:", domain, flush=True)
    good = sorted((r for sql, r in selected.items() if sql not in conflicts), key=lambda r: r["source_id"])
    distribution = Counter()
    POOL.parent.mkdir(parents=True, exist_ok=True)
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(dir=POOL.parent, delete=False) as out:
            tmp = Path(out.name)
            checksum = sha256()
            for r in good:
                sql = r["sql_text"]
                r["template_sha256"] = digest(r["template_sql"])
                r["campaign_ids"] = sorted(campaigns.get(sql, ()))
                r["source_occurrences"] = multiplicities[sql]
                line = (json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n").encode()
                checksum.update(line)
                out.write(line)
                distribution[r["domain"], r["source_label"], r["template_id"]] += 1
        if POOL.exists():
            if file_digest(POOL) != checksum.hexdigest():
                raise ValueError("Existing source pool differs; use a new version for a different selection")
        else:
            os.replace(tmp, POOL)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)
    pins = json.loads(ARCHIVE_PIN.read_bytes())
    for name in members:
        members[name].update(pins["members"][name])
    summary = {
        "source": "https://zenodo.org/records/21068333", "version": "v2",
        "purpose": "development candidate pool; source labels only, not independent review or final test",
        "source_row_numbering": "0-based logical CSV record after header",
        "archive_bytes": SIZE, "archive_md5_as_published": "9fd0668bd5c229b1e63771d9d50972bd",
        "checked_central_directory_tail_sha256": TAIL_SHA256, "full_archive_md5_recomputed": False,
        "members": members, "row_selection": "lowest SHA256 of unique original SQL within each domain/template/label",
        "max_per_operation_label": PER_OPERATION_LABEL, "all_source_conflict_scan": True,
        "unique_candidates_before_global_exclusions": len(selected), "excluded_conflicting_or_ambiguous_sql": len(conflicts),
        "rows": len(good), "pool_sha256": checksum.hexdigest(),
        "operation_template_repository": "https://github.com/gquetel/adapt-sql",
        "operation_template_revision": TEMPLATE_COMMIT, "operation_files_sha256": template_hashes,
        "campaign_grouping": campaign_summary(campaigns_per_template),
        "previous_development_template_check": previous_template_check(configured),
        "counts_by_domain_label_operation": [
            {"domain": d, "source_label": y, "template_id": t, "rows": n}
            for (d, y, t), n in sorted(distribution.items())],
    }
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("Candidate pool:", len(good), checksum.hexdigest(), flush=True)
    return summary


def campaign_summary(by_domain):
    a, b = DOMAINS
    return {
        "key": ["domain", "attack_id"],
        "source_definition": "The publisher identifies rows from one attack campaign with attack_id; domain releases assign IDs separately.",
        "source_reference": "https://zenodo.org/records/21068333",
        "raw_ids_reused_across_domains": len(by_domain[a].keys() & by_domain[b].keys()),
        "domains": {d: {
            "sql_injection_campaign_ids": len(values),
            "attack_bearing_templates": len(set().union(*values.values())),
            "campaigns_spanning_several_templates": sum(len(ops) > 1 for ops in values.values()),
            "maximum_templates_per_campaign": max(map(len, values.values())),
        } for d, values in by_domain.items()},
    }


if __name__ == "__main__":
    acquire()
