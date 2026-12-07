"""Fit the agreed search on grouped training folds and retain out-of-fold predictions."""
import argparse
import csv
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import warnings

import numpy as np
import scipy
import sklearn
from sklearn.metrics import confusion_matrix
from threadpoolctl import threadpool_limits

from mysql_ml_data import BUNDLE_SHA256, TARGET_VERSION, load_development, training_folds
from mysql_ml_pipeline import MODELS, VIEWS, make_classifier, make_preprocessor
from storage import Storage


CLASSES = ("legit", "sqli", "privilege", "exfiltration", "obfuscated")
C_VALUES = (0.01, 0.1, 1.0, 10.0)


def atomic_write(path, data):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        temp.write(data)
        name = temp.name
    try:
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def encoded(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def fingerprint(train, folds, seed):
    digest = hashlib.sha256()
    versions = [BUNDLE_SHA256, TARGET_VERSION, seed, sys.version, sklearn.__version__, scipy.__version__, np.__version__]
    digest.update(encoded(versions))
    for name in ("mysql_ml_tuning", "mysql_ml_pipeline", "mysql_ml_data", "sql_views",
                 "superviz_observed_parameters", "mysql_release_features"):
        digest.update(Path(__file__).with_name(name + ".py").read_bytes().replace(b"\r\n", b"\n"))
    for row, label in zip(train.inputs, train.labels, strict=True):
        digest.update(encoded([row["features"], label["sql_sha256"], label["group_id"], label["target_class"]]))
    for _, held in folds:
        digest.update(np.asarray(held, dtype="<i4").tobytes())
    return digest.hexdigest()


def parameters(model):
    for weight in (None, "balanced"):
        if model == "random_forest":
            for depth in (12, None):
                for leaf in (1, 5):
                    yield {"max_depth": depth, "min_samples_leaf": leaf, "class_weight": weight}
        else:
            for value in C_VALUES:
                yield {"C": value, "class_weight": weight}


def recall_and_macro(matrix):
    tp = matrix.diagonal()
    total = matrix.sum(0) + matrix.sum(1)
    return tp / matrix.sum(1), float(np.mean(2 * tp / total))


def evaluate_oof(true, predicted, folds):
    details = []
    pooled = np.zeros((len(CLASSES), len(CLASSES)), dtype=int)
    for number, (fit, held) in enumerate(folds, start=1):
        matrix = confusion_matrix(true[held], predicted[held], labels=CLASSES)
        pooled += matrix
        recall, macro = recall_and_macro(matrix)
        details.append({"fold": number, "train_rows": len(fit), "held_rows": len(held),
                        "macro_f1": macro, "recall": dict(zip(CLASSES, recall.tolist()))})
    recall, _ = recall_and_macro(pooled)
    return {"folds": details, "mean_macro_f1": float(np.mean([row["macro_f1"] for row in details])),
            "worst_class_recall": float(recall.min()), "oof_recall": dict(zip(CLASSES, recall.tolist())),
            "oof_confusion": pooled.tolist()}


def rank(trial):
    return trial["mean_macro_f1"], trial["worst_class_recall"]


def boundary_candidates(trials):
    for weight in (None, "balanced"):
        series = {t["params"]["C"]: t for t in trials if t["params"]["class_weight"] == weight}
        if not series:
            continue
        winner = max(series, key=lambda value: rank(series[value]))
        if winner == C_VALUES[0]:
            neighbor, extra = C_VALUES[1], winner / 10
        elif winner == C_VALUES[-1]:
            neighbor, extra = C_VALUES[-2], winner * 10
        else:
            continue
        best, next_to_best = series[winner], series[neighbor]
        wins = sum(a["macro_f1"] > b["macro_f1"] for a, b in zip(best["folds"], next_to_best["folds"]))
        if best["mean_macro_f1"] > next_to_best["mean_macro_f1"] and wins >= 2:
            yield {"C": extra, "class_weight": weight}


def fold_matrices(train, view, folds):
    matrices = []
    for fit, held in folds:
        preprocessor = make_preprocessor(view)
        fit_inputs = [train.inputs[i] for i in fit]
        held_inputs = [train.inputs[i] for i in held]
        matrices.append((preprocessor.fit_transform(fit_inputs), preprocessor.transform(held_inputs)))
    return matrices


def compute_trial(model, params, y, folds, matrices, seed, jobs):
    predictions = np.empty(len(y), dtype=y.dtype)
    notes = []
    start = time.monotonic()
    for number, ((fit, held), (matrix, held_matrix)) in enumerate(zip(folds, matrices, strict=True), start=1):
        classifier = make_classifier(model, params, seed=seed, jobs=jobs)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            classifier.fit(matrix, y[fit])
            predictions[held] = classifier.predict(held_matrix)
        notes.extend({"fold": number, "type": warning.category.__name__, "message": str(warning.message)}
                     for warning in caught)
    return {"predictions": predictions.tolist(), "fit_predict_seconds": round(time.monotonic() - start, 3),
            "warnings": notes}


def run_tuning(train, directory, *, seed=42, jobs=2):
    folds = training_folds(train)
    directory = Path(directory)
    run_id = fingerprint(train, folds, seed)
    cache = directory / "cache" / run_id
    cache.mkdir(parents=True, exist_ok=True)
    y = np.array([label["target_class"] for label in train.labels])
    trials, winners, best_predictions = [], [], {}
    with threadpool_limits(limits=1):
        for view in VIEWS:
            matrices = None
            for model in MODELS:
                candidates = []
                model_predictions = {}

                def trial(params):
                    nonlocal matrices
                    key = hashlib.sha256(encoded([model, view, params])).hexdigest()
                    path = cache / (key + ".json.gz")
                    if path.exists():
                        saved = json.loads(gzip.decompress(path.read_bytes()))
                    else:
                        if matrices is None:
                            matrices = fold_matrices(train, view, folds)
                        saved = compute_trial(model, params, y, folds, matrices, seed, jobs)
                        atomic_write(path, gzip.compress(encoded(saved), compresslevel=3, mtime=0))
                    predictions = np.asarray(saved["predictions"])
                    if predictions.shape != y.shape or not np.isin(predictions, CLASSES).all():
                        raise ValueError(f"Invalid cached predictions: {path}")
                    summary = {"id": key, "model": model, "view": view, "params": params,
                               "fit_predict_seconds": saved["fit_predict_seconds"], "warnings": saved["warnings"],
                               **evaluate_oof(y, predictions, folds)}
                    model_predictions[key] = predictions
                    candidates.append(summary)
                    print(f"{view} {model} {params} CV={summary['mean_macro_f1']:.4f} "
                          f"warnings={len(saved['warnings'])}", flush=True)

                for params in parameters(model):
                    trial(params)
                if model != "random_forest":
                    for params in list(boundary_candidates(candidates)):
                        trial(params)
                best = max(candidates, key=rank)
                trials.extend(candidates)
                winners.append(best)
                best_predictions[f"{model}_{view}"] = model_predictions[best["id"]]
    fold_ids = np.zeros(len(y), dtype=int)
    for number, (_, held) in enumerate(folds, start=1):
        fold_ids[held] = number
    with tempfile.NamedTemporaryFile(mode="w", newline="", encoding="utf-8", dir=directory, delete=False) as tmp:
        writer = csv.writer(tmp)
        writer.writerow(["sql_sha256", "fold", "group_id", "target_class", *best_predictions])
        for i, label in enumerate(train.labels):
            writer.writerow([label["sql_sha256"], fold_ids[i], label["group_id"], y[i],
                             *(array[i] for array in best_predictions.values())])
    os.replace(tmp.name, directory / "oof_predictions.csv")
    result = {"fingerprint": run_id, "seed": seed, "classes": list(CLASSES), "trials": trials,
              "folds": [len(held) for _, held in folds], "best_by_view": winners,
              "best_by_model": {model: max((t for t in winners if t["model"] == model), key=rank)
                                for model in MODELS}}
    atomic_write(directory / "tuning.json", json.dumps(result, indent=2, allow_nan=False).encode() + b"\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    train, _ = load_development(Storage())
    run_tuning(train, args.directory, jobs=args.jobs, seed=args.seed)
