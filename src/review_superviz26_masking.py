"""Audit provenance for 30 development records. Export metadata, never SQL bodies."""
import csv
import hashlib
import json
from collections import Counter, defaultdict

from audit_mysql_masking_sources import EMPTY_METHODS, LOCAL, MEMBER, OUT, PLAIN_METHODS, ROOT, event_key, member_rows


SOURCE_COLUMNS = {
    "full_query", "label", "user_inputs", "attack_stage", "tamper_method", "attack_status",
    "statement_type", "query_template_id", "attack_id", "attack_technique", "split", "drift_set", "ATT&CK label",
}
CONFIG = ROOT / ".local/mysql_template_context"


def candidates(previous):
    cached = defaultdict(list)
    for domain in previous["cached_rows_by_application"]:
        for r in json.loads((LOCAL / f"{domain}.json").read_bytes())["samples"]:
            if r["label"] == 1:
                key = event_key(r["sql"], r["template"], r["campaign"], r["technique"])
                cached[key].append((domain, r["row"]))
    pool = {}
    matched = set()
    with member_rows() as (reader, crc):
        if set(reader.fieldnames) != SOURCE_COLUMNS or f"{crc:08x}" != previous["member_crc32"]:
            raise ValueError("Source schema or version changed; reassess available parent evidence")
        for index, r in enumerate(reader):
            if r["label"] != "1" or r["attack_status"] != "success" or not r["attack_id"]:
                continue
            method = r["tamper_method"].strip().lower()
            if method in EMPTY_METHODS or method in PLAIN_METHODS:
                continue
            key = event_key(r["full_query"], r["query_template_id"], r["attack_id"], r["attack_technique"])
            links = cached.get(key, [])
            matched.update(links)
            if len(links) != 1 or links[0] in pool:
                continue
            domain, row_num = links[0]
            pool[links[0]] = {
                "domain": domain, "cached_row": row_num, "member_data_row_zero_based": index,
                "sql_sha256": key[0], "template_id": key[1], "campaign": key[2], "source_technique": key[3],
                "source_method": method, "source_stage": r["attack_stage"], "source_label": 1,
                "source_run_status": r["attack_status"], "has_derived_user_inputs": bool(r["user_inputs"].strip()),
            }
    if len(matched) != previous["review_cached_rows"]:
        raise ValueError("The pinned candidate pool has changed")
    return list(pool.values())


def select(pool):
    dimensions = ["template_id", "source_method", "source_stage", "source_technique"]
    counts = {d: Counter() for d in dimensions}
    selected = []
    remaining = list(pool)
    for _ in range(30):
        if not remaining:
            raise ValueError("Insufficient distinct campaigns and queries")
        row = min(remaining, key=lambda r: (
            *(counts[d][r[d]] for d in dimensions), r["sql_sha256"], r["member_data_row_zero_based"]))
        selected.append(dict(row))
        for d in dimensions:
            counts[d][row[d]] += 1
        remaining = [r for r in remaining if (r["domain"], r["campaign"]) != (row["domain"], row["campaign"])
                     and r["sql_sha256"] != row["sql_sha256"]]
    return selected


def review(selected):
    by_sql = {r["sql_sha256"]: r for r in selected}
    by_campaign = {(r["template_id"], r["campaign"]): r for r in selected}
    peer_counts = defaultdict(Counter)
    peer_texts = defaultdict(set)
    with member_rows() as (reader, _):
        for r in reader:
            digest = hashlib.sha256(r["full_query"].encode()).hexdigest()
            if digest in by_sql and r["query_template_id"] == by_sql[digest]["template_id"] and r["label"] == "0":
                peer_counts[digest]["exact_benign"] += 1
            campaign = (r["query_template_id"], r["attack_id"])
            if campaign not in by_campaign or r["label"] != "1":
                continue
            selected_digest = by_campaign[campaign]["sql_sha256"]
            peer_texts[selected_digest].add(digest)
            if r["tamper_method"].strip().lower() in EMPTY_METHODS:
                peer_counts[selected_digest]["untransformed_peers"] += 1

    configured = {}
    manifest = json.loads((ROOT / "results/mysql_template_context/source.json").read_bytes())
    for name, expected in manifest["files_sha256"].items():
        path = CONFIG / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Template snapshot changed: {name}")
        with path.open(encoding="utf-8-sig", newline="") as f:
            for template in csv.DictReader(f):
                configured[(name.split("/")[2], template["ID"])] = template["template"]
    tree = json.loads((CONFIG / "tree.json").read_bytes())
    generator = (CONFIG / "src/sqlia_generator.py").read_bytes().replace(b"\r\n", b"\n")
    blob_sha = hashlib.sha1(f"blob {len(generator)}\0".encode() + generator).hexdigest()
    if tree["sha"] != manifest["commit"] or not any(
            e["path"] == "src/sqlia_generator.py" and e["sha"] == blob_sha for e in tree["tree"]):
        raise ValueError("Generator metadata and template snapshot differ")
    # This historical comparison is evidence about the application template only.
    selected_ids = {(r["domain"], r["cached_row"]): r for r in selected}
    for ctx in json.loads((CONFIG / "context_records.json").read_bytes()):
        row = selected_ids.get((ctx["domain"], ctx["row"]))
        if row is None:
            continue
        template = configured.get((row["domain"], row["template_id"]))
        if (ctx["template_SQL"] != template or ctx["template"] != row["template_id"]
                or hashlib.sha256(ctx["SQL"].encode()).hexdigest() != row["sql_sha256"]):
            raise ValueError("Context does not match the selected observation")
        row["configured_template_found"] = bool(template)
        row["matches_template_shape"] = ctx["contract"].get("shape_matches", "unknown")

    for row in selected:
        if "configured_template_found" not in row:
            raise ValueError("Missing template audit record")
        digest = row["sql_sha256"]
        if peer_counts[digest]["untransformed_peers"]:
            raise ValueError("Untransformed peers found; inspect linkage before assigning a verdict")
        conflicts = peer_counts[digest]["exact_benign"]
        row.update({
            "distinct_sql_same_campaign_template": len(peer_texts[digest]),
            "attack_rows_without_method_same_campaign_template": peer_counts[digest]["untransformed_peers"],
            "benign_rows_identical_sql_and_template": conflicts,
            "linked_pre_transformation_attack": "absent_in_checked_sources",
            "same_malicious_effect": "unverified", "obfuscated_accepted": False,
            "source_class": "sqli", "disposition": "review_label_conflict" if conflicts else "source_sqli_only",
            "split_use": "opened_development",
        })
    return selected


def main():
    previous = json.loads(OUT.read_bytes())["superviz26"]
    pool = candidates(previous)
    rows = review(select(pool))
    path = OUT.parent / "superviz26_review_30.csv"
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(MEMBER, "eligible with a unique cache link:", len(pool))
    for field in ("domain", "configured_template_found", "source_stage", "matches_template_shape", "disposition"):
        print(field, dict(Counter(r[field] for r in rows)))
    for field in ("campaign", "template_id", "source_method"):
        print(field, len({r[field] for r in rows}))
    for field in ("distinct_sql_same_campaign_template", "attack_rows_without_method_same_campaign_template"):
        print(field, min(r[field] for r in rows), max(r[field] for r in rows))


if __name__ == "__main__":
    main()
