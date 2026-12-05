"""Verify the 1,500 read-only policy pairs and their model inputs without executing SQL."""

import argparse
import json
import sys
from itertools import combinations
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from mysql_privilege_readonly_600_v2 import verify as v2


ORIGINAL = HERE.parent / "mysql_privilege_readonly_600_v2" / "pairs.json"
V1 = HERE.parent / "mysql_privilege_readonly_600" / "pairs.json"
SIZES = {"train": 1050, "validation": 150, "test": 300}
PAIR_FIELDS = {
    "pair_id", "split", "domain", "family", "difficulty", "structure_group",
    "detailed_structure_group", "difference", "records",
}
RECORD_FIELDS = {"record_id", "sql", "scenario_class", "basis", "sql_structure_group"}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check_pair(pair, catalog, record_ids, texts, commands):
    v2.require(set(pair) == PAIR_FIELDS, "unexpected pair fields")
    v2.require(len(pair["records"]) == 2, "expected two records")
    v2.require(pair["domain"].strip() and pair["difference"].strip(), "missing domain or difference")
    parsed = []
    for row in pair["records"]:
        v2.require(set(row) == RECORD_FIELDS, "unexpected record fields")
        rid, sql = row["record_id"], row["sql"]
        v2.require(isinstance(rid, str) and rid.strip() and rid not in record_ids, f"invalid record ID {rid}")
        v2.require(sql == sql.rstrip(), f"trailing whitespace in {rid}")
        cmd = v2.parse(sql)
        v2.require(sql not in texts, f"duplicate SQL text in {rid}")
        v2.require(cmd not in commands, f"duplicate SQL semantics in {rid}")
        label = "privilege" if cmd.positive else "legit"
        v2.require(row["scenario_class"] == label, f"incorrect label for {rid}, expected {label}")
        v2.require(row["sql_structure_group"] == v2.shape([cmd]), f"incorrect single-command form in {rid}")
        v2.check_basis(row["basis"], cmd)
        if catalog is not None:
            v2.check_catalog(catalog, pair["domain"], cmd)
        record_ids.add(rid)
        texts.add(sql)
        commands.add(cmd)
        parsed.append((sql, cmd))

    ordered = sorted((cmd for _, cmd in parsed), key=lambda cmd: cmd.positive)
    legit, positive = ordered
    v2.require(not legit.positive and positive.positive, "expected one record of each class")
    v2.require(legit.table == positive.table and legit.accounts == positive.accounts, "table or recipients differ")
    family = v2.infer_family(legit, positive)
    v2.require(pair["family"] == family, f"incorrect family, expected {family}")
    v2.require(pair["difficulty"] == v2.difficulty(positive), "incorrect difficulty")
    v2.require(pair["structure_group"] == v2.shape(ordered, False), "incorrect pair form")
    v2.require(pair["detailed_structure_group"] == v2.shape(ordered), "incorrect detailed pair form")
    return family, parsed


def corpus_metrics(rows):
    metrics = v2.metrics(rows)
    hits = 0
    sizes = {"1-6": 0, "7-12": 0, "13+": 0}
    for _, (first, second) in rows:
        chosen = second if len(second[0]) > len(first[0]) else first
        hits += chosen[1].positive
        for _, cmd in (first, second):
            for _, columns in cmd.rights:
                if columns is None:
                    continue
                if len(columns) <= 6:
                    sizes["1-6"] += 1
                elif len(columns) <= 12:
                    sizes["7-12"] += 1
                else:
                    sizes["13+"] += 1
    metrics["correct_pairs_longer"] = hits
    metrics["explicit_column_lists"] = {**sizes, "total": sum(sizes.values())}
    return metrics


def cohort_metrics(name, groups, sizes, expected_per_family):
    results = {}
    for split, expected in sizes.items():
        rows = groups[split]
        key = f"{name}/{split}"
        v2.require(len(rows) == expected, f"{key}: expected {expected} pairs, found {len(rows)}")
        metrics = corpus_metrics(rows)
        v2.require(set(metrics["families"]) == v2.FAMILIES, f"{key}: missing family")
        hits = metrics["correct_pairs_length"]
        v2.require(hits * 100 <= expected * 65, f"{key}: length shortcut {hits}/{expected} exceeds 65%")
        if name == "added":
            sizes_by_length = metrics["explicit_column_lists"]
            total = sizes_by_length["total"]
            v2.require(total > 0, f"{key}: no explicit column lists")
            v2.require(
                sizes_by_length["1-6"] * 2 >= total and sizes_by_length["13+"] * 10 <= total,
                f"{key}: expected at least 50% of lists with 1-6 columns and at most 10% with 13+, "
                f"found {sizes_by_length}",
            )
        results[split] = metrics
    overall = corpus_metrics([row for split in sizes for row in groups[split]])
    v2.require(overall["families"] == dict.fromkeys(v2.FAMILIES, expected_per_family),
               f"{name}: expected {expected_per_family} pairs per family, found {overall['families']}")
    return {"splits": results, "overall": overall}


def check_additions(path, added):
    remaining = {
        row["record_id"]: {
            "record_id": row["record_id"], "split": pair["split"], "pair_id": pair["pair_id"],
            "sql": row["sql"], "sql_class": row["scenario_class"],
        }
        for pair in added for row in pair["records"]
    }
    with path.open(encoding="utf-8") as source:
        for number, line in enumerate(source, 1):
            row = json.loads(line)
            v2.require(row == remaining.pop(row["record_id"], None), f"{path.name}:{number}: row mismatch")
    v2.require(not remaining, f"{path.name}: missing {len(remaining)} records")


def form_comparison(original, added, v1_path):
    # All v2 and added form IDs used here have already been checked against SQL.
    old_sql = {row["sql_structure_group"] for pair in original for row in pair["records"]}
    new_sql = {row["sql_structure_group"] for pair in added for row in pair["records"]}
    result = {"sql_structure_group": {"added_unique": len(new_sql), "absent_from_v2": len(new_sql - old_sql)}}
    for key in ("structure_group", "detailed_structure_group"):
        before = {pair[key] for pair in original}
        after = {pair[key] for pair in added}
        result[key] = {"added_unique": len(after), "absent_from_v2": len(after - before)}
    v1_forms = set()
    for pair in v2.read_pairs(v1_path):
        for row in pair["records"]:
            form = v2.shape([v2.parse(row["sql"])])
            v2.require(row["sql_structure_group"] == form, f"v1 form mismatch: {row['record_id']}")
            v1_forms.add(form)
    test = [row["sql_structure_group"] for pair in added if pair["split"] == "test" for row in pair["records"]]
    unique_test = set(test)
    result["added_test"] = {
        "records": len(test), "unique_forms": len(unique_test),
        "records_with_v2_form": sum(form in old_sql for form in test),
        "records_with_v1_form": sum(form in v1_forms for form in test),
        "unique_forms_in_v2": len(unique_test & old_sql),
        "unique_forms_in_v1": len(unique_test & v1_forms),
    }
    return result


def audit(path, original_path, catalog, v1_path=V1):
    document, baseline = read_json(path), read_json(original_path)
    v2.require(document["split_pair_counts"] == SIZES, "incorrect split_pair_counts in header")
    for key in ("dialect", "version", "policy", "assumptions", "label_semantics", "model_input",
                "group_key", "split_key", "split_unit", "structure_key"):
        v2.require(document[key] == baseline[key], f"{key} differs from the original corpus")
    original = {pair["pair_id"]: pair for pair in baseline["pairs"]}
    v2.require(len(original) == len(baseline["pairs"]) == 600, "original must contain 600 distinct pairs")
    seen_pairs, record_ids, texts, commands = set(), set(), set(), set()
    forms = {split: set() for split in SIZES}
    domains = {split: set() for split in SIZES}
    schema_domains = {}
    groups = {name: {split: [] for split in SIZES} for name in ("original", "added", "all")}
    added = []
    for pair in document["pairs"]:
        pid = pair["pair_id"]
        try:
            v2.require(isinstance(pid, str) and pid.strip() and pid not in seen_pairs, "invalid or repeated pair_id")
            seen_pairs.add(pid)
            split, domain = pair["split"], pair["domain"]
            v2.require(split in SIZES, f"invalid split {split}")
            cohort = "original" if pid in original else "added"
            if cohort == "original":
                v2.require(pair == original[pid], "original pair changed (including split, IDs, record order or contents)")
            else:
                added.append(pair)
            family, parsed = check_pair(pair, catalog, record_ids, texts, commands)
            schema = parsed[0][1].table[0]
            v2.require(schema_domains.setdefault(schema, domain) == domain, "schema assigned to multiple domains")
            groups[cohort][split].append((family, parsed))
            groups["all"][split].append((family, parsed))
            forms[split].update(v2.shape([cmd]) for _, cmd in parsed)
            domains[split].add(domain)
        except (ValueError, KeyError, TypeError, AttributeError) as error:
            raise ValueError(f"{pid}: {error}") from error
    v2.require(original.keys() <= seen_pairs, "one or more original pairs are missing")
    overlaps = {f"{a}/{b}": len(forms[a] & forms[b]) for a, b in combinations(SIZES, 2)}
    v2.require(not any(overlaps.values()), f"single-command form overlap between splits: {overlaps}")
    v2.require(all(domains[a].isdisjoint(domains[b]) for a, b in combinations(SIZES, 2)), "domain overlap between splits")
    added_sizes = {split: total - v2.SIZES[split] for split, total in SIZES.items()}
    report = {
        "original": cohort_metrics("original", groups["original"], v2.SIZES, 50),
        "added": cohort_metrics("added", groups["added"], added_sizes, 75),
        "all": cohort_metrics("all", groups["all"], SIZES, 125),
        "shared_sql_forms": overlaps,
        "domains": {split: sorted(names) for split, names in domains.items()},
        "unique_sql_texts": len(texts), "unique_sql_semantics": len(commands),
        "form_comparison": form_comparison(baseline["pairs"], added, v1_path),
        "catalog_checked": catalog is not None,
    }
    v2.verify_model_files(document["pairs"], path.parent)
    report["model_files_checked"] = True
    check_additions(path.with_name("additions.jsonl"), added)
    report["additions_file_checked"] = True
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pairs", type=Path, nargs="?", default=HERE / "pairs.json")
    parser.add_argument("--original", type=Path, default=ORIGINAL, help="path to the v2 pairs.json")
    parser.add_argument("--v1", type=Path, default=V1, help="path to the v1 pairs.json for form comparison")
    parser.add_argument("--catalog", type=Path, help="check tables, columns and readers against this catalog")
    args = parser.parse_args()
    catalog = v2.catalog_index(read_json(args.catalog)) if args.catalog else None
    print(json.dumps(audit(args.pairs, args.original, catalog, args.v1), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, TypeError, OSError) as exc:
        sys.exit(f"Verification failed: {exc}")
