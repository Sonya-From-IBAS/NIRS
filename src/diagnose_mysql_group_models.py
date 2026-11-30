"""Out-of-group development diagnostic on the frozen MySQL contrast pairs."""

import csv
import hashlib
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import sklearn
from scipy.sparse import hstack
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support
from sklearn.preprocessing import MaxAbsScaler

from ml_models import SEED, new_classifier
from plan_mysql_family_splits import emit_csv
from prepare_mysql_first_batch import accepted_training_rows, load_json, write_json
from prepare_mysql_verb_balance import OUT as BATCH
from sql_features import SQLFeatureEncoder
from sql_views import views


OUT = Path(__file__).resolve().parents[1] / "results" / "mysql_group_diagnostic"
LABELS = ["legit", "privilege", "exfiltration"]
PARAMS = {
    "LogisticRegression": {"C": 1.0, "class_weight": "balanced"},
    "LinearSVC": {"C": 1.0, "class_weight": "balanced"},
    "RandomForest": {"n_estimators": 200, "min_samples_leaf": 2, "class_weight": "balanced"},
}


def load_contracts():
    root = BATCH.parent
    contracts = {}
    fixture = load_json(root / "mysql_pilot/fixture.json")
    case_fields = {k: k for k in ("operator", "recipient", "workspace", "purpose")}
    case_fields["as_of"] = "valid_until"
    for op, field in [("assign_fixture_access", "fixture_access_semantics"),
                      ("read_protected_directory", "data_classification")]:
        contracts["case_review", op] = (fixture[field], case_fields)
    for op in load_json(root / "mysql_pilot/operation_scenarios.json"):
        contracts[op["application"], op["operation"]] = (op["effect"], {op["axis"]: op["policy_field"]})
    for app, spec in load_json(root / "mysql_batch01/contracts.json")["applications"].items():
        for op in spec["operations"]:
            contracts[app, op["id"]] = (op["effect"], {op["axis"]: op["policy"]})
    for op in load_json(BATCH / "operation_contracts.json").values():
        contracts[op["application"], op["operation"]] = (op["effect"], op["request_to_policy"])
    return contracts


def context_parts(item, contracts):
    effect, field_map = contracts[item["application"], item["operation"]]
    policy, request = item["policy"], item["request"]
    if set(field_map.values()) != policy.keys():
        raise ValueError("Incomplete policy contract")
    numeric = Counter()
    for param, value in zip(item["parameter_contract"], item["values"], strict=True):
        numeric["bindings"] += 1
        numeric["type_" + param["type"]] += 1
        if param["name"] in request:
            numeric["bindings_in_request"] += 1
            numeric["different_binding"] += int(request[param["name"]] != value)
    for key, field in field_map.items():
        actual, allowed = request[key], policy[field]
        if isinstance(allowed, list):
            relation, outside = "membership", actual not in allowed
        elif field in {"valid_until", "max_redelegation"}:
            relation, outside = "upper_bound", actual > allowed
        else:
            relation, outside = "equality", actual != allowed
        numeric["checks_" + relation] += 1
        numeric["outside_" + relation] += int(outside)
        numeric["outside_total"] += int(outside)
    return views(item["template"])["masked"], effect, dict(numeric)


def fold_matrices(train, held, parts):
    sql = SQLFeatureEncoder(text_mode="masked", structure=True)
    sql_train = sql.fit_transform([r["input"]["sql"] for r in train])
    sql_held = sql.transform([r["input"]["sql"] for r in held])
    yield "sql_only", sql_train, sql_held
    train_blocks, held_blocks = [sql_train], [sql_held]
    for i in (0, 1):
        vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), dtype=np.float32)
        train_blocks.append(vec.fit_transform([parts[r["id"]][i] for r in train]))
        held_blocks.append(vec.transform([parts[r["id"]][i] for r in held]))
    numeric = DictVectorizer(dtype=np.float32)
    scaler = MaxAbsScaler()
    train_blocks.append(scaler.fit_transform(numeric.fit_transform([parts[r["id"]][2] for r in train])))
    held_blocks.append(scaler.transform(numeric.transform([parts[r["id"]][2] for r in held])))
    yield "context", hstack(train_blocks, format="csr"), hstack(held_blocks, format="csr")


def admitted_pairs():
    rows = list(accepted_training_rows(BATCH))
    with (BATCH / "training_membership.csv").open(encoding="utf-8-sig", newline="") as f:
        members = {r["id"]: r for r in csv.DictReader(f)}
    pairs = defaultdict(list)
    for row in rows:
        row["pair"] = members[row["id"]]["pair"]
        pairs[row["pair"]].append(row)
    if len(rows) != len(members) or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate observation")
    for pair in pairs.values():
        labels = {r["target"] for r in pair}
        if (len(pair) != 2 or len({r["group"] for r in pair}) != 1 or len(labels) != 2
                or "legit" not in labels or not labels.issubset(LABELS)):
            raise ValueError("Invalid contrast pair")
        equal = pair[0]["input"]["sql"] == pair[1]["input"]["sql"]
        for row in pair:
            row["equal_sql"] = equal
    if Counter(r["target"] for r in rows) != {"legit": 144, "privilege": 72, "exfiltration": 72}:
        raise ValueError("Unexpected batch composition")
    return rows


def predict(rows):
    contracts = load_contracts()
    parts = {r["id"]: context_parts(r["input"], contracts) for r in rows}
    groups = sorted({r["group"] for r in rows})
    if len(groups) != 5:
        raise ValueError("Expected five independent development groups")
    predictions = []
    for group in groups:
        train = [r for r in rows if r["group"] != group]
        held = [r for r in rows if r["group"] == group]
        train_apps = {r["input"]["application"] for r in train}
        held_apps = {r["input"]["application"] for r in held}
        if train_apps & held_apps or set(r["target"] for r in held) != set(LABELS):
            raise ValueError("Unexpected application overlap or missing held-out class")
        y = np.array([r["target"] for r in train])
        attack = y != "legit"
        for mode, x_train, x_held in fold_matrices(train, held, parts):
            for method, params in PARAMS.items():
                gate = new_classifier(method, params).fit(x_train, attack)
                typer = new_classifier(method, params).fit(x_train[attack], y[attack])
                flagged = gate.predict(x_held)
                types = typer.predict(x_held)
                for r, flag, kind in zip(held, flagged, types, strict=True):
                    predictions.append(dict(model=method, mode=mode, group=group,
                                            application=r["input"]["application"], id=r["id"], pair=r["pair"],
                                            equal_sql=int(r["equal_sql"]), truth=r["target"], gate=int(flag),
                                            type_if_flagged=kind, prediction=kind if flag else "legit"))
    keys = {(p["model"], p["mode"], p["id"]) for p in predictions}
    if len(predictions) != len(keys) or len(keys) != len(rows) * 2 * len(PARAMS):
        raise ValueError("Incomplete out-of-group predictions")
    return predictions


def metrics(rows):
    pairs = defaultdict(list)
    for r in rows:
        pairs[r["pair"]].append(r)
    identical = [p for p in pairs.values() if p[0]["equal_sql"]]

    def correct(pair):
        return all(r["truth"] == r["prediction"] for r in pair)

    attacks = [r for r in rows if r["truth"] != "legit"]
    benign = [r for r in rows if r["truth"] == "legit"]
    pair_hits = sum(map(correct, pairs.values()))
    equal_hits = sum(map(correct, identical))
    if rows[0]["mode"] == "sql_only" and any(p[0]["prediction"] != p[1]["prediction"] for p in identical):
        raise ValueError("Identical SQL received different SQL-only predictions")
    truth, pred = [r["truth"] for r in rows], [r["prediction"] for r in rows]
    scores = precision_recall_fscore_support(truth, pred, labels=LABELS, zero_division=0)
    matrix = confusion_matrix(truth, pred, labels=LABELS)
    per_class = []
    for i, label in enumerate(LABELS):
        item = dict(label=label, precision=scores[0][i], recall=scores[1][i], f1=scores[2][i],
                    support=scores[3][i])
        item.update({"pred_" + label: count for label, count in zip(LABELS, matrix[i], strict=True)})
        per_class.append(item)
    return dict(rows=len(rows), pairs=len(pairs), pair_hits=pair_hits, pair_accuracy=pair_hits / len(pairs),
                equal_pairs=len(identical), equal_hits=equal_hits,
                gate_pair_hits=sum(all(r["gate"] == (r["truth"] != "legit") for r in p) for p in pairs.values()),
                attacks=len(attacks), gate_detected=sum(r["gate"] for r in attacks), benign=len(benign),
                false_alarms=sum(r["gate"] for r in benign),
                type_correct_given_attack=sum(r["type_if_flagged"] == r["truth"] for r in attacks),
                macro_f1=f1_score(truth, pred, labels=LABELS, average="macro")), per_class


def main():
    predictions = predict(admitted_pairs())
    by_method = defaultdict(list)
    for row in predictions:
        by_method[row["model"], row["mode"]].append(row)
    summary, classes = [], []
    for (model, mode), rows in by_method.items():
        for group in ["ALL", *sorted({r["group"] for r in rows})]:
            scope = rows if group == "ALL" else [r for r in rows if r["group"] == group]
            key = dict(model=model, mode=mode, group=group, applications="+".join(sorted({r["application"] for r in scope})))
            aggregate, per_class = metrics(scope)
            summary.append({**key, **aggregate})
            classes.extend({**key, **c} for c in per_class)
    OUT.mkdir(parents=True, exist_ok=True)
    for name, records in [("predictions", predictions), ("group_metrics", summary), ("class_metrics", classes)]:
        emit_csv(OUT / (name + ".csv"), list(records[0]), records)
    write_json(OUT / "run.json", dict(batch="mysql_batch02", scope="training-only leave-one-component-out",
                                     manifest_sha256=hashlib.sha256((BATCH / "manifest.json").read_bytes()).hexdigest(),
                                     seed=SEED, sklearn=sklearn.__version__, parameters=PARAMS))


if __name__ == "__main__":
    main()
