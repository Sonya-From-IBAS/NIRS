"""Screen inert source records, balance the selection by operation and build v3."""
import argparse
from collections import Counter, defaultdict, deque
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

from assemble_mysql_sql_v2 import digest, lines, normalized_key, set_groups
from mysql_release_features import extract_features
from review_mysql_sql_labels import read_votes
from storage import ROOT, Storage, file_hash
from superviz_observed_parameters import SQL_TOKENS

LOCAL = ROOT / ".local/superviz26_balanced"
OUT = ROOT / "results/mysql_superviz_balanced"
SOURCE = LOCAL / "source.jsonl"
BASE = "mysql-sql-only-v2"
VERSION = "mysql-sql-only-v3"
TARGET = {"train": 1400, "validation": 200, "diagnostic": 400}
SALT = "v3/balanced-by-operation/1/"


def rank(value):
    return digest(SALT + value)


def json_file(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def json_lines(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n", dir=path.parent, delete=False) as file:
        tmp = Path(file.name)
        try:
            for row in rows:
                file.write(json.dumps(row, ensure_ascii=False, separators=(",", ":"), sort_keys=True) + "\n")
        except BaseException:
            file.close()
            tmp.unlink(missing_ok=True)
            raise
    try:
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def previous():
    with Storage().connect() as conn:
        conn.execute("SET TRANSACTION READ ONLY")
        rows = conn.execute("""
            SELECT r.sql_sha256,r.sql_text,r.sql_class,r.obfuscated,r.source,r.source_id,r.group_id,
                   g.split,r.evidence,f.features
            FROM nirs.mysql_sql_v2_records r JOIN nirs.mysql_sql_v2_features f USING(release_id,sql_sha256)
            JOIN nirs.mysql_sql_v2_groups g USING(release_id,group_id)
            WHERE r.release_id=%s ORDER BY r.sql_sha256
        """, (BASE,)).fetchall()
        quarantine = {r["sql_sha256"] for r in conn.execute("""
            SELECT DISTINCT r.sql_sha256 FROM nirs.mysql_sql_quarantine q
            JOIN nirs.mysql_records r USING (release_id,record_id)
        """)}
    if len(rows) != 13167 or sum(r["split"] == "transfer" for r in rows) != 64:
        raise ValueError("Frozen base release is incomplete")
    return rows, quarantine


def review_pool():
    from superviz26_balanced_review import assess

    pin = json.loads((OUT / "source.json").read_bytes())
    if file_hash(SOURCE) != pin["pool_sha256"]:
        raise ValueError("Source candidate pool differs from its provenance manifest")
    frozen, quarantine = previous()
    votes = read_votes()
    heldout = [r for r in frozen if r["split"] == "transfer"]
    protected = {normalized_key(r["sql_text"]) for r in frozen if r["source"] != "superviz26"}
    held_apps = {r["evidence"]["application"].casefold() for r in heldout if r["source"] == "superviz26_app_holdout"}
    held_templates = {r["evidence"]["template_sha256"] for r in heldout if r["source"] == "superviz26_app_holdout"}
    group_for = {r["evidence"]["template_fingerprint"]: (r["group_id"], r["split"])
                 for r in frozen if r["source"] == "superviz26"}
    counts = defaultdict(Counter)
    source_by_key = defaultdict(dict)
    templates, assignments = {}, {}
    for row in lines(SOURCE):
        label = row["source_label"]
        counts["input"][label] += 1
        if label not in {"legit", "sqli"} or row["domain"].casefold() not in {"ourairports","sakila"}:
            raise ValueError("Unexpected source/domain")
        key = row["sql_sha256"]
        if digest(row["sql_text"]) != key or digest(row["template_sql"]) != row["template_sha256"]:
            raise ValueError("Corrupt source text or reference template")
        if key in quarantine:
            counts["quarantine"][label] += 1
            continue
        op = row["domain"] + "/" + row["template_id"]
        if op not in templates:
            templates[op] = normalized_key(row["template_sql"])
        template = templates[op]
        if op not in assignments:
            assignments[op] = group_for.get(template)
        if row["template_sha256"] in held_templates or row["domain"].casefold() in held_apps:
            counts["heldout_template_or_app"][label] += 1
            continue
        norm = normalized_key(row["sql_text"])
        if norm in protected:
            counts["protected_text"][label] += 1
            continue
        # Rank representatives without accessing classifier outputs or class-specific probabilities.
        bucket = source_by_key[norm]
        if label not in bucket or rank(row["source_id"]) < rank(bucket[label]["source_id"]):
            bucket[label] = row
    if not templates:
        raise ValueError("No trusted source operations found")
    group_rows = []
    for op, template in sorted(templates.items()):
        keys = ["op/" + op, "template/" + template]
        if assignments[op]:
            keys.append("old/" + assignments[op][0])
        group_rows.append({"op": op, "_keys": keys})
    set_groups(group_rows, "superviz26/v3")
    groups = {r["op"]: r["group_id"] for r in group_rows}
    fixed = {}
    for op, assignment in assignments.items():
        if assignment and fixed.setdefault(groups[op], assignment[1]) != assignment[1]:
            raise ValueError("A source group bridges previously distinct partitions")
    eligible = []
    for norm, bucket in source_by_key.items():
        if len(bucket) != 1:
            for label in bucket:
                counts["normalized_label_conflict"][label] += 1
            continue
        label,row = next(iter(bucket.items()))
        verdict = assess(row["sql_text"], row["template_sql"], label, previous_votes=votes.get(row["sql_sha256"]))
        counts["review/" + verdict["reason"]][label] += 1
        if verdict["accepted"]:
            if verdict["sql_class"] != label:
                raise ValueError("Admission and source disagree")
            op = row["domain"] + "/" + row["template_id"]
            eligible.append(dict(row, operation_key=op, group_id=groups[op], fixed_split=fixed.get(groups[op]),
                                 review_reason=verdict["reason"], mechanisms=list(verdict["mechanisms"]),
                                 review_rubric=verdict["rubric"], previous_ballot=row["sql_sha256"] in votes))
    json_lines(LOCAL / "eligible.jsonl", eligible)
    json_file(LOCAL / "screening.json", {"counts": counts, "normalized_unique": len(source_by_key),
                                        "eligible": dict(Counter(r["source_label"] for r in eligible))})


def interleave(buckets):
    queues = deque(deque(sorted(rows, key=lambda r: rank(r["source_id"])))
                   for _, rows in sorted(buckets.items(), key=lambda item: rank(str(item[0]))))
    while queues:
        queue = queues.popleft()
        yield queue.popleft()
        if queue:
            queues.append(queue)


def close_pairs(bucket, quota):
    """Reserve some naturally similar-length controls without editing either SQL."""
    from superviz26_matched_controls import paired_by_length

    def plain(row):
        return not any(t.lastgroup in {"line_comment", "block_comment", "exec_comment"}
                       for t in SQL_TOKENS.finditer(row["sql_text"]))

    pairs = paired_by_length(filter(plain, bucket["sqli"]), filter(plain, bucket["legit"]),
                             text_length=lambda r: len(r["sql_text"]), row_key=lambda r: r["sql_sha256"])
    return sorted(pairs, key=lambda p: rank(p[0]["sql_sha256"] + p[1]["sql_sha256"]))[:quota // 3]


def choose():
    rows = list(lines(LOCAL / "eligible.jsonl"))
    reviewers = [json.loads((OUT / name).read_bytes()) for name in ("review_a.json", "review_b.json")]
    reviewed = set(reviewers[0])
    if len(reviewed) != 96 or reviewed != reviewers[1].keys():
        raise ValueError("Both original blinded audits must cover the same 96 events")
    frozen, _ = previous()
    former = {normalized_key(r["sql_text"]) for r in frozen if r["source"] == "superviz26"}
    former_hashes = {r["sql_sha256"] for r in frozen if r["source"] == "superviz26"}
    removed = Counter()
    uncertain = Counter()
    buckets = defaultdict(lambda: defaultdict(list))
    operation_group, fixed = {}, {}
    for row in rows:
        key = row["sql_sha256"]
        if key in reviewed and any(vote[key]["label"] != row["source_label"] for vote in reviewers):
            uncertain[row["source_label"]] += 1
            continue
        if row["sql_sha256"] in former_hashes or normalized_key(row["sql_text"]) in former:
            removed[row["source_label"]] += 1
            continue
        op, group = row["operation_key"], row["group_id"]
        operation_group[op] = group
        buckets[op][row["source_label"]].append(row)
        if row["fixed_split"]:
            fixed[group] = row["fixed_split"]
    # Enforce class balance within each template as well as within each partition.
    capacities = {op:min(len(b["legit"]),len(b["sqli"])) for op,b in buckets.items()}
    group_cap = Counter()
    for op, n in capacities.items():
        group_cap[operation_group[op]] += n
    assigned, totals = dict(fixed), Counter()
    for group, part in fixed.items():
        totals[part] += group_cap[group]
    for group in sorted(group_cap.keys()-fixed.keys(), key=lambda g: (-group_cap[g], rank(g))):
        part = min(TARGET, key=lambda s: totals[s]/TARGET[s])
        totals[part] += group_cap[group]
        assigned[group] = part
    if any(totals[s] < target for s,target in TARGET.items()):
        raise ValueError(f"Insufficient paired operation capacity {dict(totals)}")
    chosen, matched_counts = [], Counter()
    for part, target in TARGET.items():
        ops = sorted((op for op,n in capacities.items() if n and assigned[operation_group[op]] == part), key=rank)
        quotas = Counter()
        while sum(quotas.values()) < target:
            for op in ops:
                if quotas[op] < capacities[op]:
                    quotas[op] += 1
                    if sum(quotas.values()) == target:
                        break
        for op, n in quotas.items():
            pairs = close_pairs(buckets[op], n)
            paired_ids = {row["sql_sha256"] for pair in pairs for row in pair}
            matched_counts[part] += len(pairs)
            for pair in pairs:
                chosen.extend(dict(row, split=part) for row in pair)
            for label in ("legit","sqli"):
                families = defaultdict(list)
                for row in buckets[op][label]:
                    if row["sql_sha256"] not in paired_ids:
                        families[(row.get("source_technique", ""), tuple(row["mechanisms"]))].append(row)
                for _, row in zip(range(n - len(pairs)), interleave(families)):
                    chosen.append(dict(row, split=part))
    chosen.sort(key=lambda r:r["sql_sha256"])
    json_lines(LOCAL / "chosen.jsonl", chosen)
    records = [{k: r[k] for k in ("sql_sha256","source_id","group_id","split")} | {"sql_class": r["source_label"]}
               for r in chosen]
    json_file(OUT / "selection.json", {"version":VERSION,
              "source_pool_sha256":json.loads((OUT / "source.json").read_bytes())["pool_sha256"],
              "old_public_eligible_rows_excluded":dict(removed),
              "similar_length_no_comment_pairs_reserved":dict(matched_counts),
              "blind_veto_on_otherwise_eligible_rows":dict(uncertain), "records":records})
    # Source-blind label audit, independently readable by hash, never a model-quality score.
    sample = []
    for part in TARGET:
        for label in ("legit","sqli"):
            strata = defaultdict(list)
            for row in chosen:
                if row["split"] == part and row["source_label"] == label:
                    strata[(row["domain"],row["operation_key"])].append(row)
            sample.extend(row for _,row in zip(range(16),interleave(strata)))
    json_lines(LOCAL / "blind_cards.jsonl", ({"key":r["sql_sha256"],"text":r["sql_text"]}
               for r in sorted(sample,key=lambda r:rank(r["sql_sha256"]))))
    print("Selected", len(records), "public SQL; blind review cards:", len(sample))


def assemble():
    base, _ = previous()
    rows = [r for r in base if r["source"] != "superviz26"]
    retained = {normalized_key(r["sql_text"]) for r in rows}
    counts = Counter()
    for r in lines(LOCAL / "chosen.jsonl"):
        norm = normalized_key(r["sql_text"])
        if norm in retained:
            raise ValueError("Normalized SQL repeats in final release")
        retained.add(norm)
        counts[r["source_label"]] += 1
        evidence = {k:r[k] for k in ("member","domain","source_row","template_id","template_sha256","campaign_ids",
                                     "source_occurrences","source_technique","review_rubric","review_reason",
                                     "mechanisms","previous_ballot")}
        rows.append(dict(sql_text=r["sql_text"], sql_sha256=r["sql_sha256"], sql_class=r["source_label"],
                         obfuscated=None, source="superviz26", source_id=r["source_id"], group_id=r["group_id"],
                         split=r["split"], evidence=evidence, features=extract_features(r["sql_text"])))
    if counts != {"legit":2000,"sqli":2000} or len(rows) != 16064:
        raise ValueError("Release membership differs from target")
    json_lines(LOCAL / "bundle.jsonl", sorted(rows,key=lambda r:r["sql_sha256"]))
    print("Assembled",len(rows),"rows")


def audit_labels():
    selected = {r["sql_sha256"]:r["source_label"] for r in lines(LOCAL / "chosen.jsonl")}
    cards = {r["key"] for r in lines(LOCAL / "blind_cards.jsonl")}
    if len(cards) != 96 or not cards <= selected.keys():
        raise ValueError("Final audit must cover 96 members of the selected cohort")
    reviews = []
    for suffix in ("a", "b"):
        votes = json.loads((OUT / f"review_{suffix}.json").read_bytes())
        extra = json.loads((OUT / f"review_followup_{suffix}.json").read_bytes())
        if votes.keys() & extra.keys() or extra.keys() != cards - votes.keys():
            raise ValueError("Follow-up differs from the unchecked final cards")
        votes.update(extra)
        for key in cards:
            if votes[key]["label"] != selected[key] or not votes[key]["basis"].strip():
                raise ValueError(f"Unresolved label in final blind sample: {key}")
        reviews.append(votes)
    if reviews[0].keys() != reviews[1].keys():
        raise ValueError("The two reviewers examined different events")
    uncertain = {k for k in reviews[0] if any(v[k]["label"] == "uncertain" for v in reviews)}
    if uncertain & selected.keys():
        raise ValueError("Unresolved earlier blind event entered the final release")
    json_file(OUT / "blind_audit.json", {
        "distinct_events_reviewed": len(reviews[0]), "final_96_by_label":dict(Counter(selected[k] for k in cards)),
        "initial_uncertain_excluded":sorted(uncertain), "final_sample_sha256_ids": sorted(cards),
        "sampling": "16 events per primary label and partition; round robin by application/operation, fixed SHA order",
        "method": "two SQL-only AI reviews; separate from deterministic checks on the complete selection",
    })


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("step", choices=("review","select","audit","assemble"))
    step = cli.parse_args().step
    {"review":review_pool, "select":choose, "audit":audit_labels, "assemble":assemble}[step]()
