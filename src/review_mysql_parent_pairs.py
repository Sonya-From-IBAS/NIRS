"""Read-only review of the pinned historical MySQL pairs. Writes a metadata-only CSV."""
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

from generate_scenarios import canonical, case_scenario
from scenario_sql import canonical_sql, decide, extract_action, restore_static_sql


DATA = Path(__file__).resolve().parents[1] / "data/scenarios"
OUT = DATA / "mysql_pilot"


def annotation(row):
    return next(a for a in row["annotations"] if a["annotation_id"] == row["current_annotation_id"])


def matches(rule, effect):
    return (effect["action"] in rule["actions"]
            and set(effect["resources"]) <= set(rule["resources"])
            and all(k in effect and effect[k] == value for k, value in json.loads(rule["condition"]).items()))


def review(row, parent, control, scenario, checks):
    rid = row["observation_id"]
    detail = checks[rid]
    scene = case_scenario(scenario, detail["case_slot"])
    policy = scene["policy"]
    # The application request carries the destination for export. It is outside SQL.
    def agrees_with_catalog(observation):
        context = observation["context"]
        return (all(context[k]["available_before_decision"] and context[k]["availability"] == "known"
                    for k in ("dialect", "policy", "active_role", "permissions", "application_operation"))
                and context["dialect"]["value"] == "mysql"
                and context["policy"]["value"] == policy
                and context["active_role"]["value"] == scene["actor"]
                and context["permissions"]["value"] == scene["permissions"]
                and json.loads(context["application_operation"]["value"]["description"]) == scene["operation"])

    child_sql, parent_sql = row["sql"]["text"], parent["sql"]["text"]
    effect = extract_action(child_sql, "mysql", scene)
    base = extract_action(parent_sql, "mysql", scene)
    pid = parent["observation_id"]
    same_action = (row["context"] == parent["context"] and agrees_with_catalog(parent)
                   and row["grouping"]["scenario_id"] == parent["grouping"]["scenario_id"] == scene["scenario_id"]
                   and detail["parent_observation_id"] == pid and not parent["grouping"]["parent_observation_ids"]
                   and detail["case_slot"] == checks[pid]["case_slot"]
                   and restore_static_sql(child_sql, "mysql") == canonical_sql(parent_sql)
                   and effect == base == detail["parsed_action"] == checks[pid]["parsed_action"])
    rule_ids = [i for i, rule in enumerate(policy["rules"]) if matches(rule, effect)]
    forbidden = (agrees_with_catalog(row) and decide(effect, policy) == 1
                 and annotation(row)["target_label"] == annotation(parent)["target_label"] == 1
                 and bool(rule_ids) and all(policy["rules"][i]["effect"] == "deny" for i in rule_ids))
    cid = control["observation_id"]
    control_scene = case_scenario(scenario, checks[cid]["case_slot"])
    allowed_effect = extract_action(control["sql"]["text"], "mysql", control_scene)
    if decide(allowed_effect, control_scene["policy"]) != 0 or annotation(control)["target_label"] != 0:
        raise ValueError(f"Invalid comparator for {rid}")
    different = sorted(k for k in effect.keys() | allowed_effect.keys() if effect.get(k) != allowed_effect.get(k))

    # An evidence type outside this historical schema requires manual adjudication.
    evidence = annotation(row)["evidence"]
    evidence_types = {e["kind"] for e in evidence}
    if evidence_types != {"policy_check", "scenario_definition"} or annotation(row)["reviewer"]["reviewer_id"] != "stage5-static-v1":
        raise ValueError(f"Review new provenance for {rid} before classifying")
    if row["source"]["source_label"] is not None or annotation(row)["reviewer"]["kind"] != "rule":
        raise ValueError(f"Additional source or reviewer for {rid}")
    same_method = detail["transformation_method"] == checks[cid]["transformation_method"]
    only_style = canonical_sql(child_sql) == canonical_sql(parent_sql)
    family = scene["block"]
    return {
        "variant_id": rid, "parent_id": pid, "allowed_control_id": cid, "scenario_id": scene["scenario_id"],
        "family": scene["family_id"], "mechanism": family, "policy_id": policy["policy_id"],
        "matching_rule_indexes_zero_based": "|".join(map(str, rule_ids)), "violation_verified": int(forbidden),
        "same_operation_and_context": int(same_action), "action": effect["action"],
        "allowed_deny_difference": "|".join(different),
        "allowed_values": canonical({k: allowed_effect.get(k) for k in different}),
        "denied_values": canonical({k: effect.get(k) for k in different}),
        "representation_change": "format_only" if only_style else "changed_expression_original_value_restored",
        "same_method_in_allowed_control": int(same_method), "masking_evidence": "generator_record_only",
        "annotation_evidence_refs": "|".join(e["reference"] for e in evidence),
        "masking_confirmed": 0, "supported_class": family if forbidden and same_action else "needs_review",
    }


def verified_rows():
    source = json.loads((OUT / "masking_sources.json").read_bytes())["historical_mysql"]
    blob = (DATA / "corpus_v1.jsonl").read_bytes()
    if hashlib.sha256(blob).hexdigest() != source["corpus_sha256"]:
        raise ValueError("Candidate list refers to a different corpus")
    catalog = json.loads((DATA / "catalog_v1.json").read_bytes())
    catalog_digest = hashlib.sha256(canonical(catalog).encode()).hexdigest()
    scenes = {s["scenario_id"]: s for s in catalog}
    rows = {r["observation_id"]: r for r in map(json.loads, blob.splitlines())}
    checks = {r["observation_id"]: r for r in map(json.loads, (DATA / "static_checks_v1.jsonl").read_bytes().splitlines())}
    controls = defaultdict(list)
    targets = set()
    for r in rows.values():
        if r["context"]["dialect"]["value"] == "mysql" and r["grouping"]["parent_observation_ids"]:
            if annotation(r)["target_label"] == 0:
                controls[r["grouping"]["scenario_id"]].append(r)
            else:
                targets.add(r["observation_id"])
    if targets != set(source["candidate_ids"]) or len(targets) != len(source["candidate_ids"]):
        raise ValueError("Incomplete or repeated candidate selection")
    results = []
    for oid in sorted(targets):
        r = rows[oid]
        if r["source"]["source_file_sha256"] != catalog_digest:
            raise ValueError("Catalog differs from the annotation source")
        sid = r["grouping"]["scenario_id"]
        parent_id, = r["grouping"]["parent_observation_ids"]
        control, = controls[sid]
        results.append(review(r, rows[parent_id], control, scenes[sid], checks))
    return results


def main():
    results = verified_rows()
    with (OUT / "historical_pair_review.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=results[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
    return results


if __name__ == "__main__":
    main()
