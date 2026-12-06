"""Verify the frozen public-report release and compare it with the original 900 pairs."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
LEGACY = HERE.parent / "mysql_exfiltration_reporting_900"
sys.path.insert(0, str(LEGACY))
import diagnostics
from oracle import assess_profiles
from sql_views import lex


PAIR_COUNTS = {"train": 1470, "validation": 210, "test": 420}
LABELS = {"legit", "exfiltration"}
VALUE_FIELD = {"publication": "measured_value", "withdrawal": "bulletin_value",
               "revision": "revision_value", "consent": "consent_value",
               "embargo": "embargo_value", "minimum_group": "summary_value"}
REVISION_NULL_PROFILES = ("missing_public_revision", "missing_revision", "missing_both")
HELD_FAMILIES = {"validation": ("E25", "E26", "E27"), "test": ("E28", "E29", "E30")}


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def load_json(path):
    return json.loads(path.read_bytes())


def canonical_sql(sql):
    """Ignore whitespace and keyword/name case, while preserving literal spelling."""
    return tuple(token.text.lower() if token.kind == "word" else token.text
                 for token in lex(sql) if token.kind != "space")


def read_historical(historical):
    retained, removed_pairs, removed_ids, removed_sql = {}, set(), set(), set()
    listed = load_json(historical / "eda_metrics.json")["missing_public_revision"]["affected"]
    flagged = {row["pair_id"]: (row["split"], row["legit_record_id"]) for row in listed}
    require(len(listed) == len(flagged) == 110, "Expected 110 distinct pairs from the previous audit")
    snapshot = historical.parents[1] / "archive" / historical.name / "pairs.json"
    if not snapshot.is_file():
        snapshot = historical / "pairs.json"
    for pair in load_json(snapshot)["pairs"]:
        pid, split = pair["pair_id"], pair["split"]
        rows = {r["scenario_class"]: r for r in pair["records"]}
        require(set(rows) == LABELS and len(pair["records"]) == 2, f"{pid}: previous pair malformed")
        if pid in flagged:
            require((split, rows["legit"]["record_id"]) == flagged[pid], f"{pid}: previous audit mismatch")
            removed_pairs.add(pid)
            for row in rows.values():
                removed_ids.add(row["record_id"])
                removed_sql.add(canonical_sql(row["sql"]))
        else:
            retained[pid] = (split, pair["domain"], pair["table"], pair["scenario"], pair["family"],
                             {label: row["record_id"] for label, row in rows.items()})
    require(len(retained) == 790 and len(removed_pairs) == 110 and len(removed_ids) == 220
            and len(removed_sql) == 220, "Previous release does not match the removal list")
    return retained, removed_pairs, removed_ids, removed_sql


def read_specs(directory):
    specs, domain_names = {}, set()
    for domain in load_json(directory / "catalog.json")["domains"]:
        schema, split = domain["schema"], domain["split"]
        require(schema and schema not in domain_names and split in PAIR_COUNTS, "Invalid catalog domain")
        domain_names.add(schema)
        for table in domain["tables"]:
            spec = {"schema": schema, **table}
            location = (schema, table["table"])
            require(location not in specs and all(spec.get(k) for k in ("key", "group", "rank", "lookup", "caption")),
                    f"{location}: invalid catalog table")
            specs[location] = split, spec
    return specs


def check_exports(directory, expected):
    hashes = {}
    for split, expected_rows in expected.items():
        file = directory / (split + ".jsonl")
        data = file.read_bytes()
        hashes[file.name] = sha256(data).hexdigest()
        rows = [json.loads(line) for line in data.splitlines()]
        by_id = {r["record_id"]: r for r in rows}
        require(len(rows) == len(by_id) == PAIR_COUNTS[split] * 2 and by_id == expected_rows,
                f"{split}: duplicate ID, extra metadata or split export disagrees with pairs.json")
    return hashes


def check_record(row, spec, policy, pid):
    label, rid = row["scenario_class"], row["record_id"]
    require(row.get("basis", "").strip(), f"{rid}: missing label basis")
    profiles = ["original"]
    if label == "legit" or policy == "revision":
        profiles.append("mixed")
    if policy == "revision" and label == "legit":
        profiles.extend(REVISION_NULL_PROFILES)
    findings = assess_profiles(row["sql"], spec, profiles)
    assessed = findings["original"]
    require(assessed["rows"] > 0 and assessed["label"] == label and assessed["witness"] == row["witness"],
            f"{pid}/{rid}: original fixture disagrees with saved record")
    if label == "exfiltration":
        witness = assessed["witness"]
        require(witness["field"] == VALUE_FIELD[policy] and 1 <= witness["key"] <= 32
                and witness["removed"] + witness["added"] > 0, f"{rid}: witness does not establish scenario")
    else:
        require(assessed["witness"] is None, f"{rid}: unexpected witness for legit")
    for profile in profiles[1:]:
        require(findings[profile]["label"] == label, f"{pid}/{rid}: label changes on {profile}")
    return profiles


def validate(directory=HERE, historical=LEGACY):
    directory, historical = Path(directory), Path(historical)
    release_bytes = (directory / "pairs.json").read_bytes()
    release = json.loads(release_bytes)
    input_hashes = {"pairs.json": sha256(release_bytes).hexdigest(),
                    "catalog.json": sha256((directory / "catalog.json").read_bytes()).hexdigest()}
    del release_bytes
    require(release["dialect"] == "mysql" and release["version"] == "8.4" and release["model_input"] == "sql"
            and release["group_key"] == "pair_id", "Wrong dialect, input or group key")
    require(set(release["policies"]) == set(VALUE_FIELD), "Unexpected policy catalog")
    retained, removed_pairs, removed_ids, removed_sql = read_historical(historical)
    specs = read_specs(directory)
    pair_ids, record_ids, sqls = set(), set(), set()
    by_split, family_splits, fixture_checks = Counter(), defaultdict(set), defaultdict(Counter)
    policy_by_split, difficulty, origins = defaultdict(Counter), Counter(), Counter()
    exports = {s: {} for s in PAIR_COUNTS}
    pairs = release["pairs"]
    for pair in pairs:
        pid, split, policy, family = (pair[k] for k in ("pair_id", "split", "scenario", "family"))
        require(pid and pid not in pair_ids and pid not in removed_pairs, f"{pid}: duplicate or removed pair")
        location = pair["domain"], pair["table"]
        declared_split, spec = specs[location]
        require(split == declared_split and policy in VALUE_FIELD and family in release["families"],
                f"{pid}: catalog, split or scenario mismatch")
        require(pair.get("difficulty") in {"easy", "medium", "hard"}, f"{pid}: missing difficulty")
        schema_ids = {row["scenario_class"]: row["record_id"] for row in pair["records"]}
        require(len(pair["records"]) == 2 and set(schema_ids) == LABELS, f"{pid}: unbalanced pair")
        retained_pair = pid in retained
        require(pair.get("origin") == ("revised_previous_pair" if retained_pair else "new"),
                f"{pid}: wrong declared origin")
        if retained_pair:
            require(retained[pid] == (split, *location, policy, family, schema_ids),
                    f"{pid}: changed historical split, domain, report, scenario, ID or target")
        pair_ids.add(pid)
        origins["retained" if retained_pair else "new"] += 1
        by_split[split] += 1
        policy_by_split[split][policy] += 1
        difficulty[pair["difficulty"]] += 1
        family_splits[family].add(split)
        for row in pair["records"]:
            rid, sql, label = row["record_id"], row["sql"], row["scenario_class"]
            require(isinstance(rid, str) and rid.strip() and rid not in record_ids and rid not in removed_ids,
                    f"{pid}: empty, duplicate or removed record ID")
            require(isinstance(sql, str) and sql.strip(), f"{rid}: empty SQL")
            spelling = canonical_sql(sql)
            require(spelling not in sqls and spelling not in removed_sql, f"{rid}: duplicate or removed SQL")
            record_ids.add(rid)
            sqls.add(spelling)
            for profile in check_record(row, spec, policy, pid):
                fixture_checks[profile][label] += 1
            exports[split][rid] = {"record_id": rid, "sql": sql, "sql_class": label}
    require(by_split == PAIR_COUNTS and len(record_ids) == 4200, "Wrong release or split sizes")
    for split, expected in PAIR_COUNTS.items():
        require(all(policy_by_split[split][policy] == expected // len(VALUE_FIELD) for policy in VALUE_FIELD),
                f"{split}: unequal policy proportions")
    require(retained.keys() <= pair_ids and origins == {"retained": 790, "new": 1310},
            "Good historical pairs missing or incorrect number of new pairs")
    require(release["families"].keys() == family_splits.keys(), "Declared family missing from released records")
    for split, families in HELD_FAMILIES.items():
        require(all(family_splits.get(family) == {split} for family in families),
                f"{split}: a reserved report family is missing or crosses splits")
    hashes = check_exports(directory, exports)
    hashes.update(input_hashes)

    eda = diagnostics.run(pairs)
    masks = eda["profiles"]["all"]["mask"]
    require(masks["mixed_forms"] == 0, "Opposite target labels for the same project-masked input")
    for splits, overlap in eda["overlap"].items():
        require(all(overlap[key]["shared_distinct"] == 0 for key in ("domain", "sql", "mask")),
                f"{splits}: shared domains, exact reports or project-masked SQL")
    for filename, digest in hashes.items():
        require(sha256((directory / filename).read_bytes()).hexdigest() == digest,
                f"{filename} changed during validation")
    return {
        "pairs": len(pairs), "unique_sql_ignoring_case_and_spacing": len(sqls),
        "removed_historical_pairs": len(removed_pairs), "removed_historical_records": len(removed_ids),
        "active_pair_origin": dict(origins), "pairs_by_split": dict(by_split),
        "rows_by_class": {label: len(pairs) for label in sorted(LABELS)},
        "pairs_by_policy_and_split": policy_by_split, "difficulty_by_pairs": dict(difficulty),
        "families_by_split": {s: sorted(f for f, splits in family_splits.items() if s in splits)
                              for s in PAIR_COUNTS},
        "families_exclusive_to_split": {s: sorted(f for f, splits in family_splits.items() if splits == {s})
                                        for s in PAIR_COUNTS},
        "labels_checked_by_fixture": fixture_checks, "overlap": eda["overlap"],
        "normalized_profiles": eda["profiles"], "single_cue_diagnostics": eda["shortcuts"],
        "sha256": hashes,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=HERE)
    parser.add_argument("--historical", type=Path, default=LEGACY)
    parser.add_argument("--output", type=Path, help="Write UTF-8 JSON instead of printing it")
    options = parser.parse_args()
    result = json.dumps(validate(options.directory, options.historical), sort_keys=True,
                        ensure_ascii=False, indent=2) + "\n"
    if options.output:
        options.output.write_bytes(result.encode("utf-8"))
    else:
        print(result, end="")


if __name__ == "__main__":
    main()
