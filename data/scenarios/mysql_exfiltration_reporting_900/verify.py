"""Recheck the frozen, paired report-policy release from its delivered SQL exports."""
import hashlib
import json
import re
from collections import Counter, defaultdict
from itertools import combinations, product
from pathlib import Path
from statistics import median, quantiles

import diagnostics
from oracle import assess


HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parents[1] / "archive" / HERE.name
SPLITS = {"train": 14, "validation": 2, "test": 4}  # pairs per family and policy
FAMILIES = [f"E{i:02}" for i in range(1, 16)]
POLICIES = {"publication": "measured_value", "withdrawal": "bulletin_value", "revision": "revision_value"}
LABELS = {"legit", "exfiltration"}
COLS = {"table", "lookup", "key", "group", "rank", "caption"}
MARKERS = {
    "distinct": r"\bdistinct\b", "where": r"\bwhere\b", "case": r"\bcase\b", "sum": r"\bsum\(",
    "avg": r"\bavg\(", "count": r"\bcount\(", "group_by": r"\bgroup\s+by\b", "having": r"\bhaving\b",
    "join": r"\bjoin\b", "union_all": r"\bunion\s+all\b", "cte": r"\bwith\b",
    "order_by": r"\border\s+by\b", "multiline": r"\n",
}


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def read_catalog():
    catalog = json.loads((HERE / "catalog.json").read_bytes())["domains"]
    expected_domains = {"train": 21, "validation": 3, "test": 6}
    require(len({d["schema"] for d in catalog}) == 30, "duplicate/missing catalog schema")
    require(Counter(d["split"] for d in catalog) == expected_domains, "catalog split totals")
    names, lookup = defaultdict(set), {}
    for domain in catalog:
        schema, split = domain["schema"], domain["split"]
        names[split].add(schema)
        for obj in domain["tables"]:
            require(set(obj) == COLS and len(set(obj.values())) == len(COLS), f"ambiguous catalog: {schema}")
            require(all(re.fullmatch(r"[a-z][a-z0-9_]*", s) for s in [schema, *obj.values()]), schema)
            k = (schema, obj["table"])
            require(k not in lookup, "duplicate catalog table")
            lookup[k] = (split, {"schema": schema, **obj})
            names[split].update(obj.values())
    for a, b in combinations(SPLITS, 2):
        require(names[a].isdisjoint(names[b]), f"catalog names overlap: {a}, {b}")
    return lookup, {s: len(names[s]) for s in SPLITS}


def profile(texts):
    lens = [len(t) for t in texts]
    q1, _, q3 = quantiles(lens, n=4, method="inclusive")
    return {
        "n": len(texts), "characters": {"min": min(lens), "p25": q1, "median": median(lens),
                                       "p75": q3, "max": max(lens)},
        "markers_present": {name: sum(bool(re.search(pat, t, re.I)) for t in texts)
                            for name, pat in MARKERS.items()},
    }


def main():
    blob = (ARCHIVE / "pairs.json").read_bytes()
    release = json.loads(blob)
    require(release["dialect"] == "mysql" and release["version"] == "8.4" and
            release["model_input"] == "sql" and release["group_key"] == "pair_id", "release metadata")
    require(set(release["families"]) == set(FAMILIES) and set(release["policies"]) == set(POLICIES),
            "unknown family or policy")
    catalog, catalog_size = read_catalog()
    pairs = release["pairs"]
    require(len(pairs) == len({p["pair_id"] for p in pairs}) == 900, "pair ID or size mismatch")
    quotas, difficult, first = Counter(), Counter(), Counter()
    witnesses, outputs = defaultdict(Counter), defaultdict(list)
    export = {s: {} for s in SPLITS}
    sqls, ids, objects = set(), set(), set()
    for p in pairs:
        pid, s, f, policy = (p[k] for k in ("pair_id", "split", "family", "scenario"))
        schema_table = (p["domain"], p["table"])
        declared_split, spec = catalog[schema_table]
        require(s == declared_split and f in FAMILIES and policy in POLICIES, pid)
        objects.add(schema_table)
        quotas[s, f, policy] += 1
        difficult[p["difficulty"]] += 1
        rows = p["records"]
        require(len(rows) == 2 and {r["scenario_class"] for r in rows} == LABELS, f"{pid}: classes")
        first[rows[0]["scenario_class"]] += 1
        for r in rows:
            rid, sql, label = (r[k] for k in ("record_id", "sql", "scenario_class"))
            require(rid and rid not in ids and sql.strip() and sql not in sqls, f"{pid}: duplicate record")
            ids.add(rid)
            sqls.add(sql)
            require(r["basis"].strip(), f"{rid}: missing label basis")
            evaluated = assess(sql, spec)
            proof = evaluated["witness"]
            require(evaluated["rows"] > 0 and evaluated["label"] == label and proof == r["witness"],
                    f"{rid}: different label, witness or empty report")
            if label == "exfiltration":
                require(proof["field"] == POLICIES[policy] and 1 <= proof["key"] <= 32, f"{rid}: field")
                rank = (proof["key"] - 1) % 8 + 1
                valid = {"publication": rank % 2 == 1, "withdrawal": rank in (4, 8),
                         "revision": rank % 2 == 0}
                require(valid[policy] and proof["added"] + proof["removed"] > 0, f"{rid}: witness")
                witnesses[policy][rank] += 1
            else:
                require(proof is None, f"{rid}: uncertain negative")
            outputs[s, label].append(sql)
            export[s][rid] = dict(record_id=rid, sql=sql, sql_class=label)
    require(all(quotas[s, f, p] == SPLITS[s] for s, f, p in product(SPLITS, FAMILIES, POLICIES)),
            "unbalanced family × policy × split")
    require(objects == set(catalog), "unused catalog table or schema")
    for s, expected in export.items():
        delivered = [json.loads(line) for line in (ARCHIVE / f"{s}.jsonl").read_bytes().splitlines()]
        require(len(delivered) == len(expected) and {r["record_id"]: r for r in delivered} == expected,
                f"{s}: mismatched export, metadata leakage or duplicate ID")
    eda = diagnostics.run(pairs)
    require(eda["profiles"]["all"]["mask"]["mixed_forms"] == 0, "project mask conflicts across labels")
    for samples, overlaps in eda["overlap"].items():
        for kind in ("mask", "domain", "sql"):
            require(overlaps[kind]["shared_distinct"] == 0, f"{samples}: {kind} overlap")
    result = {
        "pairs_sha256": hashlib.sha256(blob).hexdigest(),
        "catalog_sha256": hashlib.sha256((HERE / "catalog.json").read_bytes()).hexdigest(),
        "pairs": len(pairs), "unique_sql": len(sqls), "unique_record_ids": len(ids),
        "catalog_tables": len(objects), "catalog_names_by_split": catalog_size,
        "rows_by_split": {s: {k: len(outputs[s, k]) for k in sorted(LABELS)} for s in SPLITS},
        "pairs_per_family_policy": SPLITS, "fixture_verified_labels": len(ids),
        "witness_rank_by_policy": witnesses, "difficulty_by_pairs": difficult, "first_in_pair": first,
        "surface_by_class": {k: profile([t for s in SPLITS for t in outputs[s, k]]) for k in sorted(LABELS)},
        "surface_by_split_and_class": {s: {k: profile(outputs[s, k]) for k in sorted(LABELS)} for s in SPLITS},
        "diagnostics": eda,
    }
    print(json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
