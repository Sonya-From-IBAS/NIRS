"""Fit the four-type classifiers and compare the two-stage ML detector to direct prediction."""

import csv
import gzip
import io
import json
import warnings
from collections import Counter

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import f1_score
from sklearn.naive_bayes import MultinomialNB
from threadpoolctl import threadpool_limits

from mysql_cascade_training_data import OOF, load_cascade_partition
from mysql_ml_data import BALANCED_RELEASE, BUNDLE_SHA256, TARGET_VERSION, training_folds
from mysql_ml_evaluation import CLASSES
from mysql_ml_tuning import atomic_write
from mysql_type_metrics import TYPE_CLASSES, summarize_type_chain
from report_mysql_type_stage import render
from storage import ROOT, file_hash
from train_mysql_binary import (
    MODELS, OUT as BINARY_DIR, PARAMETERS, SEED, VALUES, VIEWS,
    fit_final, make_candidate_classifier, make_encoder,
)
from train_mysql_ml import save_json


OUT = ROOT / "results/mysql_type_v3"
ARTIFACTS = ROOT / ".local/mysql_type_v3"
TASKS = {"types": TYPE_CLASSES, "flat": CLASSES}
BINARY_PREDICTIONS = BINARY_DIR / "predictions.csv.gz"
FIELDS = ("sql_sha256", "target_class", "group_id")
SCORE_COLUMNS = ("type_label", "second_type", "type_score", "second_score", "type_gap")


def class_ranking(classifier, matrix):
    """Return labels and scores for the two highest-ranked classes."""
    is_naive_bayes = isinstance(classifier, MultinomialNB)
    scores = classifier.predict_log_proba(matrix) if is_naive_bayes else classifier.decision_function(matrix)
    if not np.isfinite(scores).all():
        raise ValueError("Non-finite multiclass scores")
    order = np.argsort(-scores, axis=1, kind="stable")[:, :2]
    top = np.take_along_axis(scores, order, axis=1)
    return classifier.classes_[order], np.exp(top) if is_naive_bayes else top


def fit_on_folds(train, truth, folds, classes):
    configs = [(name, view, value) for name in MODELS for view in VIEWS for value in VALUES]
    ranks = {config: np.full((len(truth), 2), "", dtype="<U12") for config in configs}
    scores = {config: np.full((len(truth), 2), np.nan) for config in configs}
    f1 = {config: [] for config in configs}
    eligible = np.isin(truth, classes)
    for fold_id, (fit, held) in enumerate(folds, start=1):
        fit = fit[eligible[fit]]
        evaluation = eligible[held]
        fit_inputs = [train.inputs[i] for i in fit]
        held_inputs = [train.inputs[i] for i in held]
        if set(truth[fit]) != set(classes) or set(truth[held][evaluation]) != set(classes):
            raise ValueError("A task class is absent from a grouped fold")
        for view in VIEWS:
            encoder = make_encoder(view)
            fit_matrix = encoder.fit_transform(fit_inputs)
            held_matrix = encoder.transform(held_inputs)
            for name in MODELS:
                for value in VALUES:
                    config = name, view, value
                    model = make_candidate_classifier(name, value).fit(fit_matrix, truth[fit])
                    labels, top = class_ranking(model, held_matrix)
                    ranks[config][held], scores[config][held] = labels, top
                    f1[config].append(float(f1_score(truth[held][evaluation], labels[evaluation, 0],
                                                     labels=classes, average="macro")))
        print(f"{len(classes)} classes, fold {fold_id}: {len(fit)} fit / {int(evaluation.sum())} scored",
              flush=True)
    tuning = [{"model": name, "view": view, "params": {PARAMETERS[name]: value},
               "fold_macro_f1": f1[name, view, value], "mean_macro_f1": float(np.mean(f1[name, view, value]))}
              for name, view, value in configs]
    winners, predictions = {}, {}
    for name in MODELS:
        selected = max((candidate for candidate in tuning if candidate["model"] == name),
                       key=lambda candidate: candidate["mean_macro_f1"])
        config = name, selected["view"], selected["params"][PARAMETERS[name]]
        if not np.isfinite(scores[config]).all():
            raise ValueError("Missing out-of-fold predictions")
        winners[name] = selected
        predictions[name] = ranks[config], scores[config]
    return tuning, winners, predictions


def load_binary_predictions(parts):
    manifest = json.loads((BINARY_DIR / "summary.json").read_bytes())
    if (manifest["release"], manifest["target_version"], manifest["bundle_sha256"],
            manifest["fold_membership_sha256"]) != (BALANCED_RELEASE, TARGET_VERSION, BUNDLE_SHA256, file_hash(OOF)):
        raise ValueError("The first stage was trained on a different release or fold membership")
    by_split = {name: {model: {} for model in MODELS} for name in parts}
    with gzip.open(BINARY_PREDICTIONS, "rt", encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            index = by_split[row["split"]][row["model"]]
            key = row["sql_sha256"]
            if key in index:
                raise ValueError("Duplicate first-stage prediction")
            index[key] = row
    for split, partition in parts.items():
        for name, index in by_split[split].items():
            if len(index) != len(partition.labels):
                raise ValueError("The first-stage prediction population differs")
            ordered = [index[row["sql_sha256"]] for row in partition.labels]
            for source, prediction in zip(partition.labels, ordered, strict=True):
                if (any(prediction[key] != source[key] for key in FIELDS)
                        or prediction["fold"] != str(source.get("fold", ""))
                        or not np.isfinite(float(prediction["legit_score"]))):
                    raise ValueError("A prediction differs from its frozen first-stage assignment")
            by_split[split][name] = ordered
    return manifest, by_split


def prediction_rows(binary_rows, types, flat):
    type_labels, type_scores = types
    flat_labels, _ = flat
    records = []
    for binary, labels, scores, direct in zip(binary_rows, type_labels, type_scores, flat_labels, strict=True):
        best, second = scores.tolist()
        records.append({
            **{key: binary[key] for key in (*FIELDS, "fold", "legit_score")},
            "binary_label": binary["model_label"], "type_label": str(labels[0]), "second_type": str(labels[1]),
            "type_score": best, "second_score": second, "type_gap": best - second,
            "flat_label": str(direct[0]),
        })
    return records


def export_predictions(predictions):
    stream = io.StringIO(newline="")
    columns = ["split", "model", *FIELDS, "fold", "binary_label", "legit_score", *SCORE_COLUMNS, "flat_label"]
    writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    for split, models in predictions.items():
        for name, rows in models.items():
            writer.writerows(dict(row, split=split, model=name) for row in rows)
    atomic_write(OUT / "predictions.csv.gz", gzip.compress(stream.getvalue().encode(), compresslevel=3, mtime=0))


def main():
    train = load_cascade_partition("train")
    truth = np.asarray([row["target_class"] for row in train.labels])
    folds = training_folds(train)
    tuning, winners, oof, fitted = {}, {}, {}, {}
    with warnings.catch_warnings(), threadpool_limits(limits=1):
        warnings.simplefilter("error", ConvergenceWarning)
        for task, classes in TASKS.items():
            tuning[task], winners[task], oof[task] = fit_on_folds(train, truth, folds, classes)
            fit = np.flatnonzero(np.isin(truth, classes))
            fit_inputs = [train.inputs[i] for i in fit]
            fitted[task] = {name: fit_final(fit_inputs, truth[fit], config, artifact_dir=ARTIFACTS / task)
                            for name, config in winners[task].items()}

    validation = load_cascade_partition("validation")
    for key in ("sql_sha256", "group_id"):
        if {row[key] for row in train.labels} & {row[key] for row in validation.labels}:
            raise ValueError(f"{key} crosses training and validation")
    binary_manifest, binary = load_binary_predictions({"out_of_fold": train, "validation": validation})
    held = {}
    for task, candidates in fitted.items():
        held[task] = {}
        for name, (pipeline, _) in candidates.items():
            matrix = pipeline.named_steps["features"].transform(validation.inputs)
            held[task][name] = class_ranking(pipeline.named_steps["classifier"], matrix)
    predictions = {
        split: {name: prediction_rows(binary[split][name], scores["types"][name], scores["flat"][name]) for name in MODELS}
        for split, scores in (("out_of_fold", oof), ("validation", held))
    }
    type_sources = {
        part.split: {label: dict(Counter(row["source"] for row in part.labels if row["target_class"] == label))
                     for label in TYPE_CLASSES}
        for part in (train, validation)
    }
    summary = {
        "release": BALANCED_RELEASE, "target_version": TARGET_VERSION, "bundle_sha256": BUNDLE_SHA256,
        "fold_membership_sha256": file_hash(OOF), "binary_predictions_sha256": file_hash(BINARY_PREDICTIONS),
        "seed": SEED, "training_rows": len(truth), "training_types_rows": int(np.count_nonzero(truth != "legit")),
        "validation_rows": len(validation.inputs), "type_classes": list(TYPE_CLASSES),
        "type_sources": type_sources, "tuning": tuning,
        "models": {
            name: {"binary_configuration": binary_manifest["models"][name]["configuration"],
                   "type_configuration": winners["types"][name], "flat_configuration": winners["flat"][name],
                   "artifacts": {task: fitted[task][name][1] for task in TASKS},
                   **{split: summarize_type_chain(by_model[name]) for split, by_model in predictions.items()}}
            for name in MODELS
        },
    }
    OUT.mkdir(parents=True, exist_ok=True)
    save_json(OUT / "summary.json", summary)
    export_predictions(predictions)
    atomic_write(OUT / "README.md", render(summary).encode())
    for name, entry in summary["models"].items():
        scores = entry["validation"]
        print(name, "validation macro-F1", scores["flat"]["macro_f1"], scores["hierarchy"]["macro_f1"], flush=True)


if __name__ == "__main__":
    main()
