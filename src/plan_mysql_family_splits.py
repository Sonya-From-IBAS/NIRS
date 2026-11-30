"""Freeze family quotas and audit connected groups before the MySQL corpus is generated."""
import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from data_audit import TOKEN, lexical_template
from prepare_mysql_pair_pilot import OUT as PILOT, fingerprint
from split_protocol import UnionFind


PLAN = PILOT.parent / "mysql_split_plan"
LEVELS = ("лёгкий", "средний", "сложный")
AXES = {
    "privilege": {"workspace": "P01", "recipient": "P02", "valid_until": "P07",
                  "operator": "P-actor", "purpose": "P-purpose"},
    "exfiltration": {"workspace": "E02", "recipient": "E05", "purpose": "E06",
                     "operator": "E-actor", "valid_until": "E-expiry"},
}


def read_lines(path):
    return [json.loads(line) for line in path.read_bytes().splitlines() if line.strip()]


def emit_csv(path, fields, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def load_plan():
    with (PLAN / "family_quotas.tsv").open(encoding="utf-8", newline="") as f:
        plans = list(csv.DictReader(f, delimiter="\t"))
    apps = {}
    totals = defaultdict(Counter)
    index = {}
    for row in plans:
        family, role = row["family"], row["role"]
        if family in index or None in row or not all(row.values()):
            raise ValueError(f"Incomplete or repeated family: {family}")
        index[family] = row
        for app in row["applications"].split(","):
            if apps.setdefault(app, role) != role:
                raise ValueError(f"Application shared by partitions: {app}")
        for level in ("easy", "medium", "hard"):
            totals[family[0], role][level] += int(row[level])
    expected = {"train": (233,234,233), "validation": (50,50,50), "test": (50,50,50), "diagnostic": (0,0,0)}
    for block in ("P", "E"):
        for role, (easy, medium, hard) in expected.items():
            assert totals[block, role] == {"easy": easy, "medium": medium, "hard": hard}
    reserve = json.loads((PILOT / "diagnostic_reservations.json").read_bytes())
    for item in reserve["applications"]:
        assert index[item["catalog_family"]]["role"] == apps[item["application"]] == "diagnostic"
    assert all(r["role"] in expected for r in plans)
    return index


def pilot_records():
    passports = {p["id"]: p for p in json.loads((PILOT / "passports.json").read_bytes())}
    rows = read_lines(PILOT / "development_pairs.jsonl")
    index = {r["id"]: r for r in rows}
    result = []
    for row in rows:
        ref = row["reference"]
        pid = ref["parent_id"]
        base = index[pid] if pid else row
        passport_id = base["pair"].split("/mandate_")[0]
        p = passports[passport_id]
        axis = p["policy_dimension"]
        if "/" in passport_id:
            family = AXES[passport_id.split("/")[0]][axis]
        else:
            # The first duty delegation fixture actually varies recipient eligibility.
            family = {"P04": "P02", "P04-delegation": "P04"}.get(passport_id, passport_id)
        v = row["input"]
        result.append({
            "id": row["id"], "family": family, "role": "train", "application": v["application"],
            "operation": v["operation"], "pair": row["pair"], "group": row["group"], "parent_id": pid,
            "passport": passport_id, "axis": axis, "level": ref["level"], "label": ref["supported_class"],
            "use": ref["sample_use"], "approved": ref["approved_for_training"], "sql": v["sql"],
            "template": v["template"], "base_template": p["base_template"],
        })
    return result, passports


def split_shape(sql):
    text = "".join("split_identifier" if m.lastgroup == "quoted_identifier" else m.group()
                   for m in TOKEN.finditer(sql))
    return fingerprint(text)


def connected_groups(records, plans, passports):
    ids = sorted(r["id"] for r in records)
    positions = {oid: i for i, oid in enumerate(ids)}
    if len(positions) != len(records):
        raise ValueError("Repeated record ID")
    groups = UnionFind(len(ids))
    seen = {}
    reserved = {}
    reserved_groups = {}
    diagnostic_ops = {r["operation"] for r in json.loads(
        (PILOT / "diagnostic_reservations.json").read_bytes())["applications"]}
    for p in passports.values():
        role = {"main_test_reserved": "test", "diagnostic_reserved": "diagnostic"}.get(p["reservation"])
        if role:
            if reserved_groups.setdefault(p["selector_family"], role) != role:
                raise ValueError("Conflicting reserved selector families")
            for val in (p["base_template"], p["base_template"].replace("?", "1")):
                h = split_shape(val)
                if reserved.setdefault(h, role) != role:
                    raise ValueError("Conflicting reserved shapes")
    pairs = defaultdict(list)
    for row in records:
        oid, role = row["id"], row["role"]
        plan = plans[row["family"]]
        if role != plan["role"] or row["application"] not in plan["applications"].split(","):
            raise ValueError(f"Family or application assigned outside its frozen partition: {oid}")
        if row["operation"] in diagnostic_ops and role != "diagnostic":
            raise ValueError(f"Diagnostic operation reused: {oid}")
        if row["group"] in reserved_groups and reserved_groups[row["group"]] != role:
            raise ValueError(f"Reserved selector family reused: {oid}")
        if row.get("parent_id"):
            if row["parent_id"] not in positions or row["parent_id"] == oid:
                raise ValueError(f"Missing parent: {oid}")
            groups.union(positions[oid], positions[row["parent_id"]])
        pairs[row["pair"]].append(row)
        keys = [(k, row[k]) for k in ("application", "operation", "pair", "group")]
        if row.get("campaign"):
            keys.append(("campaign", row["campaign"]))
        keys.append(("exact", hashlib.sha256(row["sql"].encode()).hexdigest()))
        for field in ("sql", "template", "base_template"):
            if not row[field].strip():
                raise ValueError(f"Empty SQL or template: {oid}")
            shape = split_shape(row[field])
            if shape in reserved and reserved[shape] != role:
                raise ValueError(f"Reserved SQL shape assigned to {role}: {oid}")
            keys.append(("shape", shape))
            keys.append(("lexical", lexical_template(row[field])))
        for key in keys:
            if not key[1]:
                raise ValueError(f"Empty group key: {key[0]} for {oid}")
            groups.union(positions[oid], seen.setdefault(key, positions[oid]))
    for pair, members in pairs.items():
        families = {r["family"] for r in members}
        expected = {"P": "privilege", "E": "exfiltration", "O": "obfuscated"}[members[0]["family"][0]]
        if len(families) != 1 or Counter(r["label"] for r in members) != {"legit": 1, expected: 1}:
            raise ValueError(f"Incomplete or mismatched pair: {pair}")
    roles = {}
    components = {oid: ids[groups.find(i)] for oid, i in positions.items()}
    for r in records:
        key = components[r["id"]]
        if roles.setdefault(key, r["role"]) != r["role"]:
            raise ValueError(f"Connected group assigned to multiple partitions: {key}")
    return components


def write_coverage(records, plans):
    by_family = defaultdict(list)
    for row in records:
        if row["use"] == "policy_pair" and row["label"] != "legit":
            by_family[row["family"]].append(row)
    fields = ["family", "role", "operation", "decision", "inputs", "pilot_pairs", "pilot_levels",
              "missing_levels", "pilot_forms", "pilot_operations", "pilot_applications", "planned_pairs",
              "level_targets", "planned_easy_form", "planned_medium_form", "planned_hard_form"]
    report = []
    for family, plan in plans.items():
        group = by_family[family]
        counts = Counter(r["level"] for r in group)
        targets = [int(plan[k]) for k in ("easy", "medium", "hard")]
        report.append({
            **{k: plan[k] for k in fields[:5]}, "pilot_pairs": len(group),
            "pilot_levels": "/".join(str(counts[i]) for i in LEVELS),
            "missing_levels": ", ".join(i for i in LEVELS if not counts[i]),
            "pilot_forms": ", ".join(sorted({r["passport"] for r in group})),
            "pilot_operations": ", ".join(sorted({r["operation"] for r in group})),
            "pilot_applications": ", ".join(sorted({r["application"] for r in group})),
            "planned_pairs": sum(targets), "level_targets": "/".join(map(str, targets)),
            **{"planned_" + k + "_form": plan["form_" + k] for k in ("easy", "medium", "hard")},
        })
    emit_csv(PLAN / "coverage.csv", fields, report)
    forms = defaultdict(list)
    for family, items in by_family.items():
        for r in items:
            forms[family, r["passport"]].append(r)
    details = []
    for (family, passport), members in sorted(forms.items()):
        r = members[0]
        details.append({
            "family": family, "passport": passport, "application": r["application"],
            "operation": r["operation"], "level": r["level"], "pairs": len(members),
            "decision_field": r["axis"], "shape": split_shape(r["base_template"]),
            "shape_group": r["group"], "template": r["template"],
        })
    emit_csv(PLAN / "pilot_form_coverage.csv", list(details[0]), details)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", type=Path, help="Additional planned pair records (JSONL) to check against the pilot")
    args = parser.parse_args()
    plans = load_plan()
    rows, passports = pilot_records()
    if args.check:
        extra = read_lines(args.check)
        connected_groups(rows + extra, plans, passports)
        print(f"Partition checks passed for {len(rows)} pilot and {len(extra)} additional records.")
        return
    groups = connected_groups(rows, plans, passports)
    fields = ["id", "family", "role", "application", "operation", "group", "component", "pair", "parent_id",
              "passport", "axis", "level", "label", "use", "approved"]
    export = [{k: groups[r["id"]] if k == "component" else r[k] for k in fields} for r in rows]
    emit_csv(PLAN / "pilot_membership.csv", fields, export)
    write_coverage(rows, plans)
    print("Pilot component sizes:", sorted(Counter(groups.values()).values()))


if __name__ == "__main__":
    main()
