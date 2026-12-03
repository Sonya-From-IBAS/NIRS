"""Check prospective family reservations against design metadata without opening event rows."""
import csv
import json
from collections import Counter
from pathlib import Path

from mysql_batch_reservation import load_reserved_keys, require_working_contract
from mysql_corpus_policy import axis


ROOT = Path(__file__).resolve().parents[1]
SCENARIOS = ROOT / "data/scenarios"
DESIGN = SCENARIOS / "mysql_reference_study_v1/design.json"
BLOCKS = {"P": "privilege", "E": "exfiltration", "O": "obfuscated"}
ROLE_PAIRS = {"train": 700, "validation": 150, "test": 150}
LEVELS = ("лёгкий", "средний", "сложный")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def json_file(path):
    return json.loads(path.read_bytes())


def table(path, delimiter=","):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream, delimiter=delimiter))


def historical_design():
    quotas = table(SCENARIOS / "mysql_split_plan/family_quotas.tsv", "\t")
    masks = table(SCENARIOS / "mysql_batch03/masking_partitions.csv")
    manifest = json_file(SCENARIOS / "mysql_corpus_v1/manifest.json")
    counts = manifest["pairs_by_family_and_level"]
    roles = {r["family"]: r["role"] for r in quotas}
    for row in quotas:
        if row["role"] != "diagnostic":
            require([counts[row["family"]][level] for level in LEVELS] ==
                    [int(row[k]) for k in ("easy", "medium", "hard")],
                    f"Historical quotas and manifest disagree for {row['family']}")
    mask_parents = {r["masking_family"]: r["parent_family"] for r in masks}
    for row in masks:
        parent_role = roles[row["parent_family"]]
        require(parent_role == row["inherited_role"], "Masking family separated from its parent")
        roles[row["masking_family"]] = parent_role
    require(set(counts) == {f for f, role in roles.items() if role != "diagnostic"},
            "Historical manifest and family registry disagree")
    legacy_apps = {app for r in quotas for app in r["applications"].split(",")}
    legacy_apps.update(r["application"] for r in manifest["external"]["historical_component_matches"])
    reserved = json_file(SCENARIOS / "mysql_pilot/diagnostic_reservations.json")["applications"]
    legacy_apps.update(r["application"] for r in reserved)
    legacy_apps.update({"records_service", "OurAirports", "AdventureWorks", "Sakila", "OHR"})
    old_operations = {"protected_report"} | {r["operation"] for r in reserved}
    for row in quotas:
        if row["role"] != "diagnostic":
            family = row["family"]
            suffix = "assignment" if family.startswith("P") else "report"
            old_operations.update(f"{app}_{axis(family)}_{suffix}" for app in row["applications"].split(","))
    pilot = json_file(ROOT / "data/pilots/mysql_obfuscation_v2/contracts.json")
    old_operations.update(c["id"] for c in pilot["contracts"])
    old_operations.update(json_file(SCENARIOS / "mysql_batch02/operation_contracts.json"))
    effect_apps = json_file(SCENARIOS / "mysql_effect_pilot/contracts.json")["applications"]
    legacy_apps.update(effect_apps)
    for app in effect_apps.values():
        old_operations.update(app["routes"])
    return roles, counts, mask_parents, legacy_apps, old_operations


def check(design):
    require((design["version"], design["dialect"], design["historical_release"], design["status"]) ==
            ("mysql-reference-study-v1", "mysql", "mysql-superviz-grouped-v3", "reserved_before_generation"),
            "Unexpected study version, SQL dialect, historical release or design status")
    roles, counts, parents, old_apps, old_operations = historical_design()
    reserved = load_reserved_keys()
    train = design["train_families"]
    require(set(train) == set(BLOCKS.values()), "Expected three context blocks")
    levels = {}
    for prefix, block in BLOCKS.items():
        expected = {f for f, role in roles.items() if role == "train" and f.startswith(prefix)}
        families = train[block]
        require(isinstance(families, list) and len(families) == len(expected) and set(families) == expected,
                f"Training families differ from the historical training allocation for {block}")
        for family in families:
            require_working_contract(reserved, {"family":family})
        totals = [sum(counts[f][level] for f in families) for level in LEVELS]
        require(totals == [233, 234, 233], f"Wrong training difficulty counts for {block}")
        levels[block] = totals

    heldout_roles = Counter()
    heldout_levels = {"validation": [0, 0, 0], "test": [0, 0, 0]}
    applications = {app.casefold() for app in old_apps}
    operations = {op.casefold() for op in old_operations}
    decisions = set()
    for family in design["heldout_families"]:
        role = family["role"]
        decision = " ".join(family["decision"].casefold().split())
        require(role in heldout_levels and decision and decision not in decisions, "Unknown role or repeated/missing decision")
        decisions.add(decision)
        for field, names in (("application", applications), ("entitlement_operation", operations),
                             ("report_operation", operations)):
            name = family[field]
            require(isinstance(name, str) and name and name == name.strip() and name.casefold() not in names,
                    f"Missing or reused {field}: {name!r}")
            names.add(name.casefold())
        require_working_contract(reserved, family, {"operation":family["entitlement_operation"]},
                                 {"operation":family["report_operation"]})
        allocation = family["pairs_by_difficulty"]
        require(isinstance(allocation, list) and len(allocation) == 3 and
                all(type(n) is int and n > 0 for n in allocation) and sum(allocation) == 50,
                "Each held-out family requires 50 pairs per block across three difficulty levels")
        heldout_roles[role] += 1
        heldout_levels[role] = [a + b for a, b in zip(heldout_levels[role], allocation, strict=True)]
    require(heldout_roles == {"validation": 3, "test": 3}, "Expected three new families per held-out role")
    require(all(v == [50, 50, 50] for v in heldout_levels.values()), "Held-out difficulty totals differ")
    for block, training_counts in levels.items():
        require([sum(parts) for parts in zip(training_counts, *heldout_levels.values(), strict=True)]
                == [333, 334, 333], f"Incorrect overall difficulty balance for {block}")

    journals, underlying = design["journal_pairs_by_role"], design["underlying_obfuscation_by_role"]
    require(set(journals) == set(underlying) == set(ROLE_PAIRS), "Journal or underlying allocation lacks a role")
    for role, total in ROLE_PAIRS.items():
        expected = {"full": total * 3 // 5, "partial": total // 5, "absent": total // 5}
        require(journals[role] == expected and all(type(n) is int for n in journals[role].values()),
                f"Incorrect journal availability targets for {role}")
        require(underlying[role] == {"privilege": total // 2, "exfiltration": total // 2}
                and all(type(n) is int for n in underlying[role].values()), f"Unbalanced underlying types for {role}")
    observed = Counter()
    for family in train["obfuscated"]:
        observed[BLOCKS[parents[family][0]]] += sum(counts[family].values())
    require(observed == underlying["train"], "Underlying training quotas differ from masking-family parentage")
    return dict(train_families={b: len(fs) for b, fs in train.items()}, heldout_families=dict(heldout_roles),
                pairs_per_block_by_role=ROLE_PAIRS.copy(), context_events=2 * len(train) * sum(ROLE_PAIRS.values()))


if __name__ == "__main__":
    print(json.dumps(check(json_file(DESIGN)), indent=2))
