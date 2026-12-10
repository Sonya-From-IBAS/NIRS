"""Fit the one-stage, five-class MySQL detector or classify one SQL file locally."""

import argparse
import csv
import gzip
import io
import json
import warnings
from itertools import product
from pathlib import Path

import joblib
import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.naive_bayes import MultinomialNB
from threadpoolctl import threadpool_limits

from mysql_cascade_training_data import OOF, load_cascade_partition
from mysql_ml_data import BALANCED_RELEASE, BUNDLE_SHA256, TARGET_VERSION, training_folds
from mysql_ml_evaluation import CLASSES, class_metrics
from mysql_ml_pipeline import fitted_pipeline, make_classifier, sql_input
from mysql_ml_tuning import atomic_write, evaluate_oof, rank
from mysql_routing_thresholds import route
from report_mysql_five_class import render
from storage import ROOT, file_hash
from train_mysql_binary import MODELS, SEED, VIEWS, make_encoder, save_fitted_pipeline
from train_mysql_ml import save_json


OUT = ROOT / "results/mysql_five_class_v3"
ARTIFACTS = ROOT / ".local/mysql_five_class_v3"
PRIOR = ROOT / "results/mysql_type_v3/predictions.csv.gz"
ROUTING_SUMMARY = ROOT / "results/mysql_routing_v3/summary.json"
GRID = {
    "views": tuple(VIEWS),
    "values": (0.01, 0.1, 1.0, 10.0),
    "linear_svc_class_weight": (None, "balanced"),
    "multinomial_nb_fit_prior": (True, False),
    "multinomial_nb_extra_alpha": (3.0, 30.0, 100.0),
}
KEYS = ("sql_sha256", "group_id", "target_class")
SCORE_KEYS = tuple("score_" + label for label in CLASSES)


def candidates():
    for view, value, weight in product(GRID["views"], GRID["values"], GRID["linear_svc_class_weight"]):
        yield {"model": "linear_svc", "view": view, "params": {"C": value, "class_weight": weight}}
    for view, value, prior in product(GRID["views"], GRID["values"], GRID["multinomial_nb_fit_prior"]):
        yield {"model": "multinomial_nb", "view": view, "params": {"alpha": value, "fit_prior": prior}}
    for value in GRID["multinomial_nb_extra_alpha"]:
        yield {"model": "multinomial_nb", "view": "tfidf", "params": {"alpha": value, "fit_prior": False}}


def new_classifier(config):
    if config["model"] == "linear_svc":
        return make_classifier("linear_svc", config["params"], seed=SEED)
    return MultinomialNB(**config["params"])


def class_scores(classifier, matrix):
    """Keep predictions in sklearn tie order and publish scores in the fixed class order."""
    classifier_labels = classifier.classes_.tolist()
    if set(classifier_labels) != set(CLASSES):
        raise ValueError(f"Unexpected detector classes: {classifier_labels}")
    bayes = isinstance(classifier, MultinomialNB)
    raw = classifier.predict_log_proba(matrix) if bayes else classifier.decision_function(matrix)
    if not np.isfinite(raw).all():
        raise ValueError("Non-finite class score")
    top_two = np.argsort(-raw, axis=1, kind="stable")[:, :2]
    return classifier.classes_[top_two], (np.exp(raw) if bayes else raw)[:, [classifier_labels.index(c) for c in CLASSES]]


def fit_search(train, truth, folds, configurations):
    tuning = list(configurations)
    views = dict.fromkeys(config["view"] for config in tuning)
    labels = [np.empty((len(truth), 2), dtype=truth.dtype) for _ in tuning]
    scores = [np.full((len(truth), len(CLASSES)), np.nan) for _ in tuning]
    for fold_id, (fit, held) in enumerate(folds, start=1):
        fit_inputs = [train.inputs[i] for i in fit]
        held_inputs = [train.inputs[i] for i in held]
        for view in views:
            encoder = make_encoder(view)
            fit_matrix, held_matrix = encoder.fit_transform(fit_inputs), encoder.transform(held_inputs)
            for index, config in enumerate(tuning):
                if config["view"] == view:
                    classifier = new_classifier(config).fit(fit_matrix, truth[fit])
                    labels[index][held], scores[index][held] = class_scores(classifier, held_matrix)
        print(f"Finished grouped fold {fold_id}: {len(held)} scored rows per candidate", flush=True)
    for config, predictions in zip(tuning, labels, strict=True):
        config.update(evaluate_oof(truth, predictions[:, 0], folds))
        config["fold_macro_f1"] = [fold["macro_f1"] for fold in config["folds"]]
    chosen, oof = {}, {}
    for name in dict.fromkeys(config["model"] for config in tuning):
        index = max((i for i, config in enumerate(tuning) if config["model"] == name),
                    key=lambda i: rank(tuning[i]))
        if not np.isfinite(scores[index]).all():
            raise ValueError("Missing out-of-fold score")
        chosen[name], oof[name] = tuning[index], (labels[index], scores[index])
    return tuning, chosen, oof


def score_rows(partition, labels, scores):
    for member, ranked, raw in zip(partition.labels, labels, scores, strict=True):
        best, second = map(str, ranked)
        values = {label: float(value) for label, value in zip(CLASSES, raw, strict=True)}
        yield {
            **{key: member[key] for key in KEYS}, "fold": member.get("fold"),
            "predicted": best, "second_class": second, "best_score": values[best],
            "second_score": values[second], "top2_gap": values[best] - values[second],
            **{"score_" + label: value for label, value in values.items()},
        }


def compare_to_prior(validation):
    expected = {row["sql_sha256"]: row for row in validation.labels}
    old = {name: {} for name in MODELS}
    with gzip.open(PRIOR, "rt", encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["split"] != "validation":
                continue
            fingerprint = row["sql_sha256"]
            baseline = old[row["model"]]
            if (fingerprint in baseline or fingerprint not in expected
                    or any(row[key] != expected[fingerprint][key] for key in KEYS)):
                raise ValueError("Prior prediction does not match the validation population")
            baseline[fingerprint] = row["flat_label"]
    return {name: class_metrics([row["target_class"] for row in validation.labels],
                                [old[name][row["sql_sha256"]] for row in validation.labels]) for name in MODELS}


def export_predictions(path, predictions):
    stream = io.StringIO(newline="")
    columns = ["split", "model", *KEYS, "fold", "predicted", "second_class", "best_score", "second_score",
               "top2_gap", *SCORE_KEYS]
    writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    for split, by_model in predictions.items():
        for name, rows in by_model.items():
            writer.writerows(dict(row, split=split, model=name) for row in rows)
    atomic_write(path, gzip.compress(stream.getvalue().encode(), compresslevel=3, mtime=0))


def fit():
    train = load_cascade_partition("train")
    truth = np.asarray([row["target_class"] for row in train.labels])
    with threadpool_limits(limits=1), warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        tuning, chosen, oof = fit_search(train, truth, training_folds(train), candidates())
        fitted = {}
        for name, config in chosen.items():
            pipeline = fitted_pipeline(make_encoder(config["view"]), new_classifier(config)).fit(train.inputs, truth)
            fitted[name] = save_fitted_pipeline(pipeline, ARTIFACTS, name)
            print(f"Selected {name}: {config['view']} {config['params']}", flush=True)

    validation = load_cascade_partition("validation")
    for key in ("sql_sha256", "group_id"):
        if {row[key] for row in train.labels} & {row[key] for row in validation.labels}:
            raise ValueError(f"{key} crosses training and validation")
    prior = compare_to_prior(validation)
    predictions = {"out_of_fold": {}, "validation": {}}
    models = {}
    for name, (pipeline, artifact) in fitted.items():
        encoded = pipeline.named_steps["features"].transform(validation.inputs)
        labels, values = class_scores(pipeline.named_steps["classifier"], encoded)
        for split, part, response in (("out_of_fold", train, oof[name]), ("validation", validation, (labels, values))):
            predictions[split][name] = list(score_rows(part, *response))
        models[name] = {
            "configuration": chosen[name], "artifact": artifact, "prior_validation": prior[name],
            "score_type": "decision_function" if name == "linear_svc" else "predict_proba",
            **{split: class_metrics([r["target_class"] for r in results[name]], [r["predicted"] for r in results[name]])
               for split, results in predictions.items()},
        }
    summary = {
        "release": BALANCED_RELEASE, "target_version": TARGET_VERSION, "bundle_sha256": BUNDLE_SHA256,
        "fold_membership_sha256": file_hash(OOF), "prior_predictions_sha256": file_hash(PRIOR), "seed": SEED,
        "training_rows": len(truth), "validation_rows": len(validation.inputs),
        "classes": list(CLASSES), "grid": GRID, "tuning": tuning, "models": models,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    export_predictions(OUT / "predictions.csv.gz", predictions)
    atomic_write(OUT / "README.md", render(summary).encode())
    save_json(OUT / "summary.json", summary)


def predict(sql, model, *, routing_budget=None):
    if not sql.strip():
        raise ValueError("Expected one nonempty MySQL query")
    summary = json.loads((OUT / "summary.json").read_bytes())
    artifact = summary["models"][model]["artifact"]
    path = (ROOT / artifact["path"]).resolve()
    if not path.is_relative_to(ARTIFACTS.resolve()) or file_hash(path) != artifact["sha256"]:
        raise ValueError("Model path or checksum differs from the frozen experiment")
    pipeline = joblib.load(path)
    matrix = pipeline.named_steps["features"].transform([sql_input(sql)])
    labels, raw = class_scores(pipeline.named_steps["classifier"], matrix)
    best, second = labels[0].tolist()
    scores = dict(zip(CLASSES, raw[0].tolist(), strict=True))
    result = {"class": best, "second_class": second, "top2_gap": scores[best] - scores[second],
              "score_type": summary["models"][model]["score_type"], "scores": scores}
    if routing_budget is not None:
        routing = json.loads(ROUTING_SUMMARY.read_bytes())["models"][model]
        if routing["artifact_sha256"] != artifact["sha256"]:
            raise ValueError("Thresholds were fitted for a different ML model")
        policy = routing["budgets"][str(routing_budget)]["policy"]
        row = {"predicted": best, "best_score": scores[best], "top2_gap": result["top2_gap"]}
        result["routing"] = {"budget_percent": routing_budget, "score": policy["score"],
                             "value": row[policy["score"]], "review_with_kimi": route(policy, row)}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("fit", help="Tune and evaluate both models")
    classify = commands.add_parser("predict", help="Predict one SQL with the frozen model")
    classify.add_argument("sql_file", type=Path)
    classify.add_argument("--model", choices=tuple(MODELS), default="linear_svc")
    classify.add_argument("--routing-budget", type=int, choices=(5, 10, 20),
                          help="Preview the routing decision for one of the tested budgets")
    args = parser.parse_args()
    if args.command == "fit":
        fit()
    else:
        print(json.dumps(predict(args.sql_file.read_text(encoding="utf-8-sig"), args.model,
                                 routing_budget=args.routing_budget), indent=2))
