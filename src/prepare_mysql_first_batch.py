"""Static admission and first training batch for the two MySQL policy classes."""
import csv
import hashlib
import json
from collections import Counter, defaultdict

from plan_mysql_family_splits import PILOT, connected_groups, emit_csv, load_plan, pilot_records, read_lines
from prepare_mysql_pair_pilot import observation_id, render


OUT = PILOT.parent / "mysql_batch01"


def load_json(path):
    return json.loads(path.read_bytes())


def write_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")


def make_new(contracts):
    records, passports, specs = [], {}, {}
    for app, app_spec in contracts["applications"].items():
        for op in app_spec["operations"]:
            oid, axis = op["id"], op["axis"]
            low, high = op["choices"]
            params = [{"name": name, "type": "INT"} for name in op["params"]]
            assert oid not in specs and op["template"].count("?") == len(params)
            specs[oid] = op
            passports[oid] = dict(application=app, operation=oid, version=1, parameters=params,
                                   sql_template=op["template"], base_template=op["template"], level=op["level"])
            for i, limit in enumerate((low, high)):
                pair = f"{oid}/mandate_{i + 1}"
                for slot, requested in enumerate((low, high)):
                    req = dict(op["fixed"])
                    if op.get("rule") == "ceiling":
                        req["member_id"] = 51 + i
                        # Pair one changes the requested flag. Pair two changes the mandate.
                        requested, limit = (slot, 0) if i == 0 else (1, slot)
                        bound = limit
                        permitted = requested <= limit
                    else:
                        bound = [limit]
                        permitted = requested == limit
                    req[axis] = requested
                    values = [req[p["name"]] for p in params]
                    family = op["family"]
                    mechanism = "privilege" if family.startswith("P") else "exfiltration"
                    records.append({
                        "id": observation_id(pair, slot), "pair": pair, "group": oid, "role": "development",
                        "input": {"sql": render(op["template"], values), "template": op["template"],
                                  "values": values, "parameter_contract": params, "parameter_origin": "scenario_provided",
                                  "operation": oid, "operation_version": 1, "application": app, "dialect": "mysql-8.4",
                                  "actor_role": app_spec["actor_role"], "technical_permission": oid, "request": req,
                                  "policy": {op["policy"]: bound}},
                        "reference": {"supported_class": "legit" if permitted else mechanism, "level": op["level"],
                                      "sample_use": "policy_pair", "origin": "controlled_fixture", "parent_id": None,
                                      "failed_policy_checks": [] if permitted else [op["policy"]]},
                    })
    return records, passports, specs


def audit_pair(members, passport, family, axis, policy_field, actor):
    if len(members) != 2:
        raise ValueError("Expected exactly two observations")
    expected_labels = []
    for r in members:
        v, ref = r["input"], r["reference"]
        if (v["dialect"], v["application"], v["operation"], v["operation_version"], v["actor_role"],
                v["technical_permission"], v["template"], v["parameter_contract"], v["parameter_origin"]) != (
                "mysql-8.4", passport["application"], passport["operation"], passport["version"], actor,
                passport["operation"], passport["sql_template"], passport["parameters"], "scenario_provided"):
            raise ValueError("Untrusted operation or parameter contract")
        request, policy = v["request"], v["policy"]
        values = [request[p["name"]] for p in passport["parameters"]]
        if any(p["type"] != "INT" for p in passport["parameters"]) or any(
                type(i) is not int for i in values + v["values"]):
            raise ValueError("Invalid parameter types")
        if values != v["values"] or render(passport["sql_template"], values) != v["sql"]:
            raise ValueError("SQL, template and parameter values disagree")
        if v["application"] == "case_review":
            if set(policy) != {"operator","purpose","workspace","recipient","valid_until"}:
                raise ValueError("Incomplete mandate")
            failed = [k for k in policy if not (request["as_of"] <= policy[k] if k == "valid_until"
                                                 else request[k] == policy[k])]
        else:
            if set(policy) != {policy_field}:
                raise ValueError("Unexpected policy dimension")
            bound = policy[policy_field]
            if policy_field == "max_redelegation":
                if request[axis] not in (0, 1) or bound not in (0, 1):
                    raise ValueError("Invalid delegation bound")
                allowed = request[axis] <= bound
            else:
                if not isinstance(bound, list) or not bound:
                    raise ValueError("Missing policy allow-list")
                allowed = request[axis] in bound
            failed = [] if allowed else [policy_field]
        label = ("privilege" if family.startswith("P") else "exfiltration") if failed else "legit"
        if failed not in ([], [policy_field]) or ref["failed_policy_checks"] != failed or ref["supported_class"] != label:
            raise ValueError("Reference differs from policy decision")
        expected_labels.append(label)
    if expected_labels.count("legit") != 1:
        raise ValueError("Pair does not contrast a permitted and a prohibited operation")
    a, b = [r["input"] for r in members]
    differences = [(k, name) for k in ("policy", "request") for name in a[k].keys() | b[k].keys()
                   if a[k].get(name) != b[k].get(name)]
    actual_axis = "as_of" if policy_field == "valid_until" else axis
    if differences not in ([("policy", policy_field)], [("request", actual_axis)]):
        raise ValueError(f"Unexpected pair contrast: {differences}")


def run():
    plans = load_plan()
    splits, old_passports = pilot_records()
    original = read_lines(PILOT / "development_pairs.jsonl")
    old_specs = {s["family"]: s for s in load_json(PILOT / "operation_scenarios.json")}
    contracts = load_json(OUT / "contracts.json")
    new, new_passports, new_specs = make_new(contracts)
    passes = {**old_passports, **new_passports}
    initial = connected_groups(splits, plans, old_passports)
    for r in new:
        v = r["input"]
        oid = v["operation"]
        splits.append({"id": r["id"], "family": new_specs[oid]["family"], "role": "train",
                       "application": v["application"], "operation": oid, "pair": r["pair"], "group": oid,
                       "passport": oid, "label": r["reference"]["supported_class"], "parent_id": None,
                       "sql": v["sql"], "template": v["template"], "base_template": v["template"]})
    components = connected_groups(splits, plans, old_passports)
    index = {s["id"]: s for s in splits}
    pairs = defaultdict(list)
    seen = set()
    for r in original + new:
        if r["reference"]["sample_use"] == "policy_pair":
            key = json.dumps(r["input"], sort_keys=True)
            if key in seen:
                raise ValueError(f"Duplicate input: {r['id']}")
            seen.add(key)
            pairs[r["pair"]].append(r)
    ledger = []
    for pair, members in pairs.items():
        first = index[members[0]["id"]]
        family, passport_id = first["family"], first["passport"]
        p = passes[passport_id]
        if passport_id in new_specs:
            op = new_specs[passport_id]
            axis, field = op["axis"], op["policy"]
            actor = contracts["applications"][p["application"]]["actor_role"]
            source = "batch01"
        elif passport_id in old_specs:
            op = old_specs[passport_id]
            axis, field, actor, source = op["axis"], op["policy_field"], op["actor_role"], "pilot"
        else:
            axis = field = p["policy_dimension"]
            actor, source = "case_service", "pilot"
        audit_pair(members, p, family, axis, field, actor)
        for r in members:
            ledger.append({"id": r["id"], "pair": pair, "family": family, "source": source, "role": "train",
                           "label": r["reference"]["supported_class"], "component": components[r["id"]],
                           "admission": "accepted", "passport": passport_id})
    counts = Counter((r["source"],r["label"]) for r in ledger)
    assert counts == {("pilot","privilege"):28, ("pilot","exfiltration"):26, ("pilot","legit"):54,
                      ("batch01","privilege"):12, ("batch01","exfiltration"):10, ("batch01","legit"):22}
    if len(set(components.values())) <= len(set(initial.values())):
        raise ValueError("First batch added no independent group")
    accepted = {r["id"] for r in ledger}
    sizes = Counter(components[oid] for oid in accepted)
    (OUT / "observations.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in new),
                                            encoding="utf-8", newline="\n")
    emit_csv(OUT / "training_membership.csv", list(ledger[0]), ledger)
    paths = [PILOT / name for name in ("development_pairs.jsonl","fixture.json","passports.json","operation_scenarios.json")]
    paths += [OUT / name for name in ("contracts.json","observations.jsonl","training_membership.csv")]
    paths += [PILOT / "diagnostic_reservations.json", PILOT.parent / "mysql_split_plan/family_quotas.tsv"]
    by_label = Counter(r["label"] for r in ledger)
    verbs = defaultdict(Counter)
    for r in original + new:
        if r["id"] in accepted:
            verbs[r["reference"]["supported_class"]][r["input"]["sql"].split()[0]] += 1
    write_json(OUT / "manifest.json", {"version": "mysql-pe-train-batch01", "scope": "training-only",
               "pilot_pairs_accepted": counts["pilot","legit"], "new_pairs": counts["batch01","legit"],
               "excluded_alias_pairs": 20, "accepted_component_sizes": sorted(sizes.values()),
               "accepted_rows_by_class": by_label, "statement_heads": dict(verbs),
               "slots_remaining_pairs": {k: 1000 - by_label[k] for k in ("privilege", "exfiltration")},
               "sha256": {p.relative_to(PILOT.parent).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}})
    print("Accepted training groups:", sorted(sizes.values()))


def accepted_training_rows(release=OUT, *, include_tags=False):
    """Yield resolved training views; admission belongs to this batch, not the source pilot."""
    manifest = load_json(release / "manifest.json")
    for relative, expected in manifest["sha256"].items():
        if hashlib.sha256((PILOT.parent / relative).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Source differs from the admitted version: {relative}")
    sources = manifest.get("observation_sources", ["mysql_pilot/development_pairs.jsonl", "mysql_batch01/observations.jsonl"])
    if not set(sources) <= manifest["sha256"].keys():
        raise ValueError("Unpinned observation source")
    records = {r["id"]: r for source in sources for r in read_lines(PILOT.parent / source)}
    with (release / "training_membership.csv").open(encoding="utf-8-sig", newline="") as f:
        for member in csv.DictReader(f):
            if member["admission"] != "accepted" or member["role"] != "train":
                raise ValueError("Unexpected membership decision")
            record = records[member["id"]]
            row = {"id": member["id"], "input": record["input"],
                   "target": member["label"], "group": member["component"]}
            if include_tags:
                row["supported_tags"] = record["reference"].get("supported_tags", [member["label"]])
            yield row


if __name__ == "__main__":
    run()
