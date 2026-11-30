"""Training-only contrast cases; static policy checks and SQL-head shortcut audit."""
import csv
import hashlib
import json
from collections import Counter, defaultdict

from plan_mysql_family_splits import AXES, LEVELS, PILOT, connected_groups, emit_csv, load_plan, pilot_records, read_lines, split_shape
from prepare_mysql_first_batch import OUT as PREVIOUS, accepted_training_rows, audit_pair, load_json, make_new, write_json
from prepare_mysql_pair_pilot import observation_id, render


OUT = PILOT.parent / "mysql_batch02"


def case_contracts(original, passports, contracts):
    """Keep the pilot's selectors and real policy contrasts, change the modeled business effect."""
    rows, trusted, specs = [], {}, {}
    for old in original:
        source_pair = old["pair"]
        if old["input"]["application"] != "case_review" or old["reference"]["sample_use"] != "policy_pair":
            continue
        src = passports[source_pair]
        read = old["input"]["operation"] == "read_protected_directory"
        operation = "activate_case_scope" if read else "deliver_case_digest"
        mechanism = "privilege" if read else "exfiltration"
        pair = operation + "/" + old["group"]
        # Each inherited SQL form has its own versioned lookup key in the route contract.
        template = src["sql_template"] if read else src["sql_template"].replace("INSERT INTO fixture_access ", "INSERT INTO case_digest_lines ", 1)
        if not read and template == src["sql_template"]:
            raise ValueError("Missing synthetic assignment target")
        route = operation + "_" + old["group"]
        trusted[route] = {**src, "operation": route, "sql_template": template, "base_template": template}
        axis = src["policy_dimension"]
        specs[route] = {"family": AXES[mechanism][axis], "policy": axis, "axis": axis, "effect": contracts[operation]}
        v = {**old["input"], "sql": render(template, old["input"]["values"]), "template": template,
             "operation": route, "technical_permission": route}
        # Only the pair and observed request/policy are inherited; labels are checked from the new contract.
        request, policy = v["request"], v["policy"]
        failures = [k for k in policy if (request["as_of"] > policy[k] if k == "valid_until" else request[k] != policy[k])]
        rows.append({
            "id": observation_id(pair, old["id"]), "pair": pair, "group": old["group"], "role": "development",
            "input": v, "reference": {"supported_class": mechanism if failures else "legit", "level": src["level"],
                "sample_use": "policy_pair", "origin": "controlled_fixture", "parent_id": None,
                "source_observation_id": old["id"], "failed_policy_checks": failures},
        })
    return rows, trusted, specs


def score(views):
    strata = defaultdict(Counter)
    for row in views:
        if row["target"] != "legit":
            v = row["input"]
            strata[v["application"], v["sql"].split()[0]][row["target"]] += 1
    result = {}
    for app in sorted({key[0] for key in strata}):
        cells = {verb: dict(counts) for (a, verb), counts in sorted(strata.items()) if a == app}
        fixed = sum(c.get("exfiltration" if verb == "SELECT" else "privilege", 0) for verb, c in cells.items())
        result[app] = {"attack_count": sum(sum(c.values()) for c in cells.values()), "fixed_correct": fixed,
                       "best_app_verb_correct": sum(max(c.values()) for c in cells.values()), "cells": cells}
    return result


def additional_checks(views, family_by_id):
    shapes, families = defaultdict(Counter), defaultdict(Counter)
    for r in views:
        if r["target"] == "legit":
            continue
        v = r["input"]
        shapes[v["application"], split_shape(v["template"])][r["target"]] += 1
        families[family_by_id[r["id"]]][v["sql"].split()[0]] += 1
    return {"best_observed_application_shape_correct": sum(max(c.values()) for c in shapes.values()),
            "attack_statement_heads_by_family": dict(sorted(families.items()))}


def run():
    before = list(accepted_training_rows())
    original = read_lines(PILOT / "development_pairs.jsonl")
    splits, passports = pilot_records()
    config = load_json(OUT / "contracts.json")
    extra, trusted, specs = make_new(config)
    case_rows, case_trusted, case_specs = case_contracts(original, passports, config["case_review"])
    new = case_rows + extra
    trusted.update(case_trusted)
    specs.update(case_specs)
    plans = load_plan()
    with (PREVIOUS / "training_membership.csv").open(encoding="utf-8-sig", newline="") as f:
        ledger = list(csv.DictReader(f))
    previous_meta = {r["id"]: r for r in ledger}
    def add_split(row, family, lineage):
        v, ref = row["input"], row["reference"]
        splits.append({"id": row["id"], "pair": row["pair"], "group": row["group"], "role": "train",
                       "family": family, "application": v["application"], "operation": v["operation"],
                       "parent_id": lineage, "label": ref["supported_class"], "sql": v["sql"],
                       "template": v["template"], "base_template": v["template"]})
    for r in read_lines(PREVIOUS / "observations.jsonl"):
        add_split(r, previous_meta[r["id"]]["family"], None)
    groups_before = connected_groups(splits, plans, passports)
    pairs = defaultdict(list)
    for r in new:
        pairs[r["pair"]].append(r)
    for pair, members in pairs.items():
        v = members[0]["input"]
        route, app = v["operation"], v["application"]
        spec = specs[route]
        actor = "case_service" if app == "case_review" else config["applications"][app]["actor_role"]
        audit_pair(members, trusted[route], spec["family"], spec["axis"], spec["policy"], actor)
        for r in members:
            add_split(r, spec["family"], r["reference"].get("source_observation_id"))
            ledger.append({"id": r["id"], "pair": pair, "family": spec["family"], "source": "batch02",
                           "role": "train", "label": r["reference"]["supported_class"], "component": None,
                           "admission": "accepted", "passport": route})
    groups = connected_groups(splits, plans, passports)
    # An addition must not accidentally join formerly independent training applications.
    if len({groups[k] for k in groups_before}) != len(set(groups_before.values())):
        raise ValueError("Previous training components merged; inspect the new forms")
    for member in ledger:
        member["component"] = groups[member["id"]]
    after = before + [{"id": r["id"], "target": r["reference"]["supported_class"], "input": r["input"]} for r in new]
    if len({json.dumps(r["input"], sort_keys=True) for r in after}) != len(after):
        raise ValueError("Duplicate observable input")
    audit = {"before": score(before), "after": score(after)}
    for app in audit["after"].values():
        for cell in app["cells"].values():
            if cell.get("privilege", 0) != cell.get("exfiltration", 0):
                raise ValueError("Incomplete within-application SQL-head contrast")
    family_by_id = {r["id"]: r["family"] for r in ledger}
    audit["additional_checks"] = {"before": additional_checks(before, family_by_id),
                                  "after": additional_checks(after, family_by_id)}
    levels = {r["id"]: r["reference"]["level"] for r in original + read_lines(PREVIOUS / "observations.jsonl") + new}
    usage = Counter((r["family"], levels[r["id"]]) for r in ledger if r["label"] != "legit")
    for (family, level), n in usage.items():
        if n > int(plans[family][("easy","medium","hard")[LEVELS.index(level)]]):
            raise ValueError(f"Family quota exceeded: {family} {level}")
    (OUT / "observations.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in new),
                                            encoding="utf-8", newline="\n")
    emit_csv(OUT / "training_membership.csv", list(ledger[0]), ledger)
    write_json(OUT / "shortcut_audit.json", audit)
    write_json(OUT / "operation_contracts.json", {
        route: {"application": p["application"], "operation": route, "version": p["version"],
                "template": p["sql_template"], "parameters": p["parameters"],
                "effect": specs[route]["effect"],
                "request_to_policy": ({"operator": "operator", "recipient": "recipient", "workspace": "workspace",
                                       "purpose": "purpose", "as_of": "valid_until"} if p["application"] == "case_review"
                                      else {specs[route]["axis"]: specs[route]["policy"]})}
        for route, p in sorted(trusted.items())})
    old = load_json(PREVIOUS / "manifest.json")
    hashes = dict(old["sha256"])
    for path in [PREVIOUS / "manifest.json"] + [OUT / n for n in ("contracts.json", "operation_contracts.json", "observations.jsonl", "training_membership.csv", "shortcut_audit.json")]:
        hashes[path.relative_to(PILOT.parent).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    counts = Counter(r["label"] for r in ledger)
    write_json(OUT / "manifest.json", {"version": "mysql-pe-train-batch02", "scope": "training-only",
               "new_pairs": len(pairs), "accepted_rows_by_class": counts,
               "accepted_component_sizes": sorted(Counter(r["component"] for r in ledger).values()),
               "slots_remaining_pairs": {k: 1000 - counts[k] for k in ("privilege","exfiltration")},
               "observation_sources": ["mysql_pilot/development_pairs.jsonl","mysql_batch01/observations.jsonl","mysql_batch02/observations.jsonl"],
               "sha256": hashes})


if __name__ == "__main__":
    run()
