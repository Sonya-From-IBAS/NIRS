"""Read source annotations without exporting query bodies or changing any splits."""
import csv
import hashlib
import io
import json
import struct
import zipfile
from collections import Counter, defaultdict
from contextlib import contextmanager
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
LOCAL = ROOT / ".local/superviz26"
OUT = ROOT / "data/scenarios/mysql_pilot/masking_sources.json"
MEMBER = "superviz26-cd/a.csv"


def event_key(sql, template, campaign, technique):
    return (hashlib.sha256(sql.encode()).hexdigest(), template, campaign, technique.lower())


@contextmanager
def member_rows():
    """Read the complete member from the archive prefix, verifying CRC at EOF."""
    csv.field_size_limit(10 * 1024 * 1024)
    with zipfile.ZipFile(LOCAL / "zip-tail.bin") as directory:
        member = directory.getinfo(MEMBER)
    with (LOCAL / "superviz26.partial").open("rb") as raw:
        for expected in ("superviz26-cd/", MEMBER):
            header = struct.unpack("<IHHHHHIIIHH", raw.read(30))
            if header[0] != 0x04034B50 or raw.read(header[-2]).decode() != expected:
                raise ValueError("Unexpected local ZIP prefix")
            raw.seek(header[-1], 1)
        with io.TextIOWrapper(zipfile.ZipExtFile(raw, "r", member), encoding="utf-8-sig", newline="") as stream:
            yield csv.DictReader(stream), member.CRC


EMPTY_METHODS = {"", "-", "0", "none", "no", "false", "null", "nan", "n/a", "untampered"}
PLAIN_METHODS = {"lowercase", "uppercase", "randomcase", "multiplespaces"}


def audit():
    cached = defaultdict(list)
    domain_counts = {}
    for domain in ("AdventureWorks", "OHR", "OurAirports", "sakila"):
        rows = json.loads((LOCAL / f"{domain}.json").read_text(encoding="utf-8"))["samples"]
        domain_counts[domain] = len(rows)
        for r in rows:
            if r["label"] == 1:
                key = event_key(r["sql"], r["template"], r["campaign"], r["technique"])
                cached[key].append((domain, r["row"]))

    counts = Counter()
    matches = set()
    review_matches = set()
    examples = []
    example_ids = set()
    status_counts = Counter()
    with member_rows() as (reader, crc):
        for index, r in enumerate(reader):
            counts["rows"] += 1
            if r["label"] != "1":
                continue
            counts["source_attack_rows"] += 1
            if r["tamper_method"].strip().lower() in EMPTY_METHODS:
                continue
            counts["attack_rows_with_method"] += 1
            key = event_key(r["full_query"], r["query_template_id"], r["attack_id"], r["attack_technique"])
            if not r["attack_id"] or key not in cached:
                continue
            counts["matched_source_rows"] += 1
            status_counts[r["attack_status"]] += 1
            matches.update(cached[key])
            method = r["tamper_method"].strip().lower()
            if r["attack_status"] != "success" or method in PLAIN_METHODS:
                continue
            counts["review_source_rows"] += 1
            review_matches.update(cached[key])
            if len(examples) < 10 and len(cached[key]) == 1 and cached[key][0] not in example_ids:
                domain, source_row = cached[key][0]
                example_ids.add((domain, source_row))
                examples.append({"member_data_row_zero_based": index, "domain": domain, "cached_row": source_row})

    old = ROOT / "data/scenarios/corpus_v1.jsonl"
    historical = []
    for line in old.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if r["context"]["dialect"]["value"] != "mysql" or not r["grouping"]["parent_observation_ids"]:
            continue
        a = next(a for a in r["annotations"] if a["annotation_id"] == r["current_annotation_id"])
        if a["target_label"] == 1:
            assert a["reviewer"]["reviewer_id"] == "stage5-static-v1"
            historical.append(r["observation_id"])

    return {
        "superviz26": {"source_record": "Zenodo 21068333", "cached_rows_by_application": domain_counts,
            "checked_member": MEMBER, "member_crc32": f"{crc:08x}", "counts": dict(counts),
            "unique_cached_rows_matched": len(matches), "matched_source_status_counts": dict(status_counts),
            "review_cached_rows": len(review_matches), "example_links": examples,
            "review_filter": "Source status success and source method beyond the four plain case/spacing labels. Manual evidence review required.",
            "scope": "Source annotations for attack and nonempty tamper method. Exact SQL, template, campaign and technique link to an opened reservoir. Candidates only; no verified semantic parent, policy effect or independent split assigned."},
        "historical_mysql": {"corpus_sha256": hashlib.sha256(old.read_bytes()).hexdigest(),
            "candidate_ids": sorted(historical), "reviewer": "stage5-static-v1",
            "scope": "Positive derived examples with a parent, checked by the historical static policy rule. Independent masking adjudication pending."},
    }


if __name__ == "__main__":
    OUT.write_text(json.dumps(audit(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
