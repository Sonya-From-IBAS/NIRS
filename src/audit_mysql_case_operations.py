"""Trace case_review predictions to operations and isolate the effect-text input."""

import csv
import hashlib
from collections import defaultdict

import numpy as np

from diagnose_mysql_group_models import (
    BATCH, OUT as PREVIOUS, PARAMS, admitted_pairs, context_parts, fold_matrices, load_contracts,
)
from ml_models import new_classifier
from plan_mysql_family_splits import emit_csv, read_lines
from prepare_mysql_first_batch import load_json
from sql_views import views


OUT = PREVIOUS.parent / "mysql_case_operations"


def original_predictions(held):
    expected_manifest = load_json(PREVIOUS / "run.json")["manifest_sha256"]
    if hashlib.sha256((BATCH / "manifest.json").read_bytes()).hexdigest() != expected_manifest:
        raise ValueError("Diagnostic predictions refer to another batch")
    with (PREVIOUS / "predictions.csv").open(encoding="utf-8-sig", newline="") as f:
        selected = [p for p in csv.DictReader(f) if p["application"] == "case_review" and p["mode"] == "context"]
    indexed = {(p["model"], p["id"]): p for p in selected}
    if len(indexed) != len(selected) or set(indexed) != {(m, r["id"]) for m in PARAMS for r in held}:
        raise ValueError("Missing or duplicate archived predictions")
    return indexed


def linked_observations(held):
    ids = {r["id"] for r in held}
    linked = {}
    for r in read_lines(BATCH / "observations.jsonl"):
        if r["id"] in ids:
            parent = r["reference"]["source_observation_id"]
            if parent not in ids or parent in linked or r["id"] in linked or parent == r["id"]:
                raise ValueError("Invalid source link")
            linked[r["id"]] = parent
            linked[parent] = r["id"]
    if linked.keys() != ids:
        raise ValueError("Incomplete coverage of matched operations")
    return linked


def outside_fields(item, contracts):
    _, mapping = contracts[item["application"], item["operation"]]
    failed = []
    for key, field in mapping.items():
        value, bound = item["request"][key], item["policy"][field]
        outside = value > bound if field == "valid_until" else value != bound
        if outside:
            failed.append(field)
    return failed


def compare_routes(held, linked, index, parts, original, blank):
    sql = [views(r["input"]["sql"]) for r in held]
    comparisons = {}
    for i, row in enumerate(held):
        oid, target = row["id"], row["target"]
        if target == "legit":
            continue
        other_id = linked[oid]
        j = index[other_id]
        if {target, held[j]["target"]} != {"privilege", "exfiltration"}:
            raise ValueError("Linked attacks must have contrasting effects")
        a, b = sql[i]["structure"], sql[j]["structure"]
        changed = sorted(k for k in a.keys() | b.keys() if a.get(k, 0) != b.get(k, 0))
        comparisons[oid] = dict(linked_attack_id=other_id,
                                linked_route_same_sql=int(sql[i]["raw"] == sql[j]["raw"]),
                                linked_route_same_masked_sql=int(sql[i]["masked"] == sql[j]["masked"]),
                                differing_structure_fields=" ".join(changed),
                                linked_route_same_template=int(parts[oid][0] == parts[other_id][0]),
                                linked_route_same_numeric_context=int(parts[oid][2] == parts[other_id][2]),
                                linked_route_same_other_features=int((blank[i] != blank[j]).nnz == 0),
                                linked_route_same_full_features=int((original[i] != original[j]).nnz == 0))
    return comparisons


def main():
    rows = admitted_pairs()
    held = [r for r in rows if r["input"]["application"] == "case_review"]
    groups = {r["group"] for r in held}
    train = [r for r in rows if r["group"] not in groups]
    if len(groups) != 1 or len(train) + len(held) != len(rows):
        raise ValueError("Unexpected composition of the case_review fold")
    archived = original_predictions(held)
    linked = linked_observations(held)
    index = {r["id"]: n for n, r in enumerate(held)}
    controls = {r["pair"]: r["id"] for r in held if r["target"] == "legit"}
    contracts = load_contracts()
    parts = {r["id"]: context_parts(r["input"], contracts) for r in rows}

    # These copies exist only at transform time. An empty text makes just its TF-IDF block zero.
    copies, alternate_sql = [], []
    for r in held:
        key = "blank_effect/" + r["id"]
        template, _, numeric = parts[r["id"]]
        parts[key] = template, "", numeric
        copies.append({"id": key, "input": r["input"]})
        peer = held[index[linked[r["id"]]]]
        # Keep the entire context, including its text. Only the SQL branch sees the linked spelling.
        alternate_sql.append({"id": r["id"], "input": {"sql": peer["input"]["sql"]}})
    batches = held + copies + alternate_sql
    _, x_train, x_eval = next(block for block in fold_matrices(train, batches, parts) if block[0] == "context")
    n = len(held)
    original, blank, swapped = x_eval[:n], x_eval[n:2*n], x_eval[2*n:]
    comparisons = compare_routes(held, linked, index, parts, original, blank)
    y = np.array([r["target"] for r in train])
    attack = y != "legit"
    trace = []
    for model, params in PARAMS.items():
        detector = new_classifier(model, params).fit(x_train, attack)
        gate, swapped_gate = detector.predict(original), detector.predict(swapped)
        typer = new_classifier(model, params).fit(x_train[attack], y[attack])
        typed, blank_type = typer.predict(original), typer.predict(blank)
        swapped_type = typer.predict(swapped)
        for i, r in enumerate(held):
            oid = r["id"]
            previous = archived[model, oid]
            final = typed[i] if gate[i] else "legit"
            if ((previous["truth"], previous["pair"], previous["group"], int(previous["gate"]),
                 previous["type_if_flagged"], previous["prediction"]) !=
                    (r["target"], r["pair"], r["group"], gate[i], typed[i], final)):
                raise ValueError(f"Could not reproduce archived prediction: {model} {oid}")
            if r["target"] == "legit":
                continue
            control_id = controls[r["pair"]]
            item = r["input"]
            failed = outside_fields(item, contracts)
            if len(failed) != 1 or outside_fields(held[index[control_id]]["input"], contracts):
                raise ValueError("Inconsistent matched controls")
            operation = item["operation"]
            family, sep, form = operation.rpartition("_")
            route = family if sep and form.startswith("D") and form[1:].isdigit() else operation
            trace.append(dict(model=model, route=route, operation=operation, pair=r["pair"], attack_id=oid,
                              control_id=control_id, truth=r["target"], violated_policy_field=failed[0],
                              gate=int(gate[i]), type_given_attack=typed[i], final=final,
                              control_final=archived[model, control_id]["prediction"],
                              type_with_effect_text_removed=blank_type[i], gate_with_linked_sql=int(swapped_gate[i]),
                              type_with_linked_sql=swapped_type[i], **comparisons[oid]))
    groups = defaultdict(list)
    for r in trace:
        groups[r["route"], r["model"]].append(r)
    summary = []
    for (route, model), items in sorted(groups.items()):
        summary.append(dict(route=route, model=model, attacks=len(items), gate_detected=sum(r["gate"] for r in items),
                            correct_type=sum(r["type_given_attack"] == r["truth"] for r in items),
                            correct_pair=sum(r["final"] == r["truth"] and r["control_final"] == "legit" for r in items),
                            correct_type_without_text=sum(r["type_with_effect_text_removed"] == r["truth"] for r in items),
                            type_changed_without_text=sum(r["type_with_effect_text_removed"] != r["type_given_attack"] for r in items),
                            gate_changed_with_linked_sql=sum(r["gate_with_linked_sql"] != r["gate"] for r in items),
                            type_changed_with_linked_sql=sum(r["type_with_linked_sql"] != r["type_given_attack"] for r in items)))
    OUT.mkdir(parents=True, exist_ok=True)
    for name, records in [("trace", trace), ("operations", summary)]:
        emit_csv(OUT / (name + ".csv"), list(records[0]), records)


if __name__ == "__main__":
    main()
