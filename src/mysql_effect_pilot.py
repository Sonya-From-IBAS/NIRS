"""Development-only transfer experiment for trusted operation facts."""

import csv
import hashlib
import json
import re
from collections import Counter, defaultdict

import numpy as np
import sklearn
from scipy.sparse import hstack
from sklearn.feature_extraction import DictVectorizer

from data_audit import lexical_template
from diagnose_mysql_group_models import (
    BATCH, PARAMS, OUT as PREVIOUS, admitted_pairs, context_parts, fold_matrices, load_contracts, metrics,
)
from ml_models import SEED, new_classifier
from plan_mysql_family_splits import emit_csv, split_shape
from prepare_mysql_first_batch import load_json, write_json
from prepare_mysql_pair_pilot import observation_id, render


DATA = BATCH.parent / "mysql_effect_pilot"
OUT = PREVIOUS.parent / "mysql_effect_pilot"
FRESH = "theatre_catalog"
FIELDS = ("result_destination", "recipient", "rights_change")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_facts(legacy, catalog):
    with (DATA / "legacy_effects.tsv").open(encoding="utf-8", newline="") as f:
        records = list(csv.DictReader(f, delimiter="\t"))
    reviewed = {(r["application"], r["operation"]): tuple(r[k] for k in FIELDS) for r in records}
    facts = {}
    used = set()
    for r in legacy:
        item = r["input"]
        app, operation = item["application"], item["operation"]
        key = (app, re.sub(r"_D\d+$", "", operation) if app == "case_review" else operation)
        facts[app, operation] = reviewed[key]
        used.add(key)
    if used != reviewed.keys() or len(reviewed) != len(records) or tuple(catalog["fields"]) != FIELDS:
        raise ValueError("Unexpected operation-fact inventory")
    for app, spec in catalog["applications"].items():
        for route, details in spec["routes"].items():
            facts[app, route] = tuple(details["facts"])
    vocab = ({"internal", "response", "existing_space", "unknown"}, {"named", "audience", "unknown"},
             {"granted", "unchanged", "unknown"})
    if any(len(values) != len(FIELDS) or any(v not in allowed for v, allowed in zip(values, vocab))
           for values in facts.values()):
        raise ValueError("Invalid contract facts")
    return facts


def new_examples(catalog, reference):
    rows = []
    for app, spec in catalog["applications"].items():
        if spec["routes"].keys() != reference[app].keys():
            raise ValueError("Missing independent route reference")
        for form, template in enumerate(spec["forms"], start=1):
            for route in spec["routes"]:
                for axis_index, axis in enumerate(catalog["request_to_policy"]):
                    request = dict(scope_no=10 + form, recipient=30 + axis_index, as_of=20 + form)
                    original = dict(scope_no=request["scope_no"], recipient=request["recipient"], valid_until=request["as_of"] + 1)
                    pair = f"{app}/{route}/{form}/{axis}"
                    sides = []
                    for side in (0, 1):
                        req, policy = request.copy(), original.copy()
                        if side:
                            field = catalog["request_to_policy"][axis]
                            if (form + axis_index) % 2:
                                req[axis] = policy[field] + 1
                            else:
                                policy[field] = req[axis] - 1
                        permitted = (req["scope_no"] == policy["scope_no"] and req["recipient"] == policy["recipient"]
                                     and req["as_of"] <= policy["valid_until"])
                        values = [req["scope_no"]]
                        item = dict(sql=render(template, values), template=template, values=values,
                                    parameter_contract=[{"name": "scope_no", "type": "INT"}],
                                    parameter_origin="scenario_provided", dialect=catalog["dialect"],
                                    application=app, operation=route, operation_version=1, actor_role="catalog_coordinator",
                                    technical_permission=route, request=req, policy=policy)
                        sides.append(dict(id=observation_id(pair, side), group=app, pair=pair, role=spec["role"],
                                          origin="synthetic_application_contract", input=item,
                                          target="legit" if permitted else reference[app][route]))
                    if {r["target"] for r in sides} != {"legit", reference[app][route]}:
                        raise ValueError("Incomplete policy contrast")
                    for r in sides:
                        r["equal_sql"] = sides[0]["input"]["sql"] == sides[1]["input"]["sql"]
                    rows.extend(sides)
    return rows


def signatures(rows):
    result = set()
    for r in rows:
        item = r["input"]
        result.update((k, item[k]) for k in ("application", "operation"))
        result.update((k, r[k]) for k in ("pair", "group", "id"))
        for sql in (item["template"], item["sql"]):
            result.update([("exact", sql), ("shape", split_shape(sql)), ("lexical", lexical_template(sql))])
    return result


def verify_splits(legacy, generated, catalog):
    previous = signatures(legacy)
    plans = BATCH.parent / "mysql_split_plan/family_quotas.tsv"
    with plans.open(encoding="utf-8-sig", newline="") as f:
        allocated_apps = {app for r in csv.DictReader(f, delimiter="\t") for app in r["applications"].split(",")}
    if allocated_apps & catalog["applications"].keys():
        raise ValueError("New experimental application overlaps an allocated project application")
    passports = load_json(BATCH.parent / "mysql_pilot/passports.json")
    reserved = {split_shape(text) for p in passports if p["reservation"] in {"main_test_reserved", "diagnostic_reserved"}
                for text in (p["base_template"], p["base_template"].replace("?", "1"))}
    reserved_routes = {r["operation"] for r in load_json(BATCH.parent / "mysql_pilot/diagnostic_reservations.json")["applications"]}
    audit = {}
    for app, spec in catalog["applications"].items():
        part = [r for r in generated if r["group"] == app]
        keys = signatures(part)
        if (keys & previous or any(("shape", shape) in keys for shape in reserved)
                or spec["routes"].keys() & reserved_routes):
            raise ValueError(f"Overlapping application, member, operation or SQL form: {app}")
        previous |= keys
        targets = Counter(r["target"] for r in part)
        unique_inputs = {json.dumps(r["input"], sort_keys=True) for r in part}
        if (targets != {"legit": 36, "privilege": 18, "exfiltration": 18}
                or len(unique_inputs) != len(part) or len({r["id"] for r in part}) != len(part)
                or len({split_shape(q) for q in spec["forms"]}) != 3):
            raise ValueError(f"Unexpected pilot coverage in {app}")
        audit[app] = dict(role=spec["role"], rows=len(part), pairs=len(part)//2, labels=dict(targets),
                          contracts=len(spec["routes"]), sql_forms=len(spec["forms"]))
    if ({a for a, v in audit.items() if v["role"] == "unseen_development_app"} != {FRESH}
            or sum(v["role"] == "development_fit" for v in audit.values()) != 2):
        raise ValueError("Invalid development holdout")
    return audit


def operation_features(rows, facts, hide_rights=False):
    records = []
    for r in rows:
        item = r["input"]
        values = facts[item["application"], item["operation"]]
        records.append({f"{field}={v}": 1 for field, v in zip(FIELDS, values, strict=True)
                        if v != "unknown" and not (hide_rights and field == "rights_change")})
    return records


def evaluate(train, held, parts, facts, cohort, training):
    if signatures(train) & signatures(held):
        raise ValueError("Shared fit and evaluation members or SQL forms")
    _, x_train, x_held = next(b for b in fold_matrices(train, held, parts) if b[0] == "context")
    y = np.array([r["target"] for r in train])
    attacks = y != "legit"
    vec = DictVectorizer(dtype=np.float32)
    attack_rows = [r for r in train if r["target"] != "legit"]
    extra = vec.fit_transform(operation_features(attack_rows, facts))
    train_type = hstack((x_train[attacks], extra), format="csr")
    full = hstack((x_held, vec.transform(operation_features(held, facts))), format="csr")
    partial = hstack((x_held, vec.transform(operation_features(held, facts, hide_rights=True))), format="csr")
    predictions = []
    for model, params in PARAMS.items():
        flags = new_classifier(model, params).fit(x_train, attacks).predict(x_held)
        plain = new_classifier(model, params).fit(x_train[attacks], y[attacks])
        enriched = new_classifier(model, params).fit(train_type, y[attacks])
        modes = {"context": plain.predict(x_held), "facts": enriched.predict(full),
                 "facts_rights_hidden": enriched.predict(partial)}
        for mode, types in modes.items():
            for r, flag, kind in zip(held, flags, types, strict=True):
                predictions.append(dict(cohort=cohort, training=training, mode=mode, model=model,
                                        id=r["id"], pair=r["pair"], equal_sql=int(r["equal_sql"]),
                                        operation=r["input"]["operation"], truth=r["target"], gate=int(flag),
                                        type_if_flagged=kind, prediction=kind if flag else "legit"))
    return predictions


def main():
    spec_file, ref_file = DATA / "contracts.json", DATA / "reference.json"
    catalog = load_json(spec_file)
    legacy = admitted_pairs()
    new = new_examples(catalog, load_json(ref_file))
    audit = verify_splits(legacy, new, catalog)
    facts = load_facts(legacy, catalog)
    contracts = load_contracts()
    for app, spec in catalog["applications"].items():
        for route, details in spec["routes"].items():
            contracts[app, route] = details["effect"], catalog["request_to_policy"]
    parts = {r["id"]: context_parts(r["input"], contracts) for r in legacy + new}
    additions = [r for r in new if catalog["applications"][r["group"]]["role"] == "development_fit"]
    predictions, splits = [], []
    for cohort, held in [(FRESH, [r for r in new if r["group"] == FRESH]),
                         ("case_review", [r for r in legacy if r["input"]["application"] == "case_review"])]:
        held_groups = {r["group"] for r in held}
        base = [r for r in legacy if r["group"] not in held_groups]
        for training, train in [("original", base), ("expanded", base + additions)]:
            splits.append(dict(cohort=cohort, training=training, fit_rows=len(train), held_rows=len(held),
                               fit_groups=sorted({r["group"] for r in train}), held_groups=sorted(held_groups)))
            predictions.extend(evaluate(train, held, parts, facts, cohort, training))
    by_run = defaultdict(list)
    for p in predictions:
        by_run[p["cohort"], p["training"], p["mode"], p["model"]].append(p)
    summary, classes = [], []
    for (cohort, training, mode, model), recs in by_run.items():
        key = dict(cohort=cohort, training=training, mode=mode, model=model)
        aggregate, per_class = metrics(recs)
        summary.append({**key, **aggregate})
        classes.extend({**key, **entry} for entry in per_class)
    OUT.mkdir(parents=True, exist_ok=True)
    for name, recs in [("predictions", predictions), ("metrics", summary), ("classes", classes)]:
        emit_csv(OUT / (name + ".csv"), list(recs[0]), recs)
    sources = [spec_file, ref_file, DATA / "legacy_effects.tsv", BATCH / "manifest.json"]
    for role in ("development_fit", "unseen_development_app"):
        path = DATA / (role + ".jsonl")
        with path.open("w", encoding="utf-8", newline="\n") as f:
            for r in new:
                if r["role"] == role:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
        sources.append(path)
    write_json(OUT / "run.json", dict(scope="development only", seed=SEED, sklearn=sklearn.__version__,
                                     model_parameters=PARAMS, applications=audit, splits=splits,
                                     sha256={p.relative_to(BATCH.parent).as_posix(): digest(p) for p in sources}))


if __name__ == "__main__":
    main()
