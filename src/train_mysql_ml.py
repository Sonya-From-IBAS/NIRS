"""Fit, register and evaluate the five-class SQL-only models on the pinned MySQL release."""
import argparse
import csv
import gzip
import importlib.metadata
import io
import json
from pathlib import Path
import sys
import tempfile
import warnings
from collections import Counter

import joblib
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits

from mysql_ml_data import (
    BALANCED_RELEASE, BUNDLE_SHA256, FEATURE_VERSION, TARGET_VERSION, counts,
    load_development, load_open_diagnostic,
)
from mysql_ml_evaluation import class_metrics, evaluate_partition
from mysql_ml_pipeline import MODELS, fitted_pipeline, make_classifier, make_preprocessor, predict_sql
from mysql_ml_tuning import atomic_write, run_tuning
from storage import ROOT, Storage


LOCAL = ROOT / ".local/mysql_ml_v3/cv"
RESULT = ROOT / "results/mysql_ml_v3"


def save_json(path, data):
    atomic_write(path, (json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode())


def fit_on_train(train, selected, seed, jobs, *, exclude_format=False):
    encoder = make_preprocessor(selected["view"], exclude_format=exclude_format)
    classifier = make_classifier(selected["model"], selected["params"], seed=seed, jobs=jobs)
    labels = [r["target_class"] for r in train.labels]
    with warnings.catch_warnings(record=True) as caught, threadpool_limits(limits=1):
        warnings.simplefilter("always")
        matrix = encoder.fit_transform(train.inputs)
        classifier.fit(matrix, labels)
    if any(issubclass(w.category, ConvergenceWarning) for w in caught):
        raise ValueError(f"{selected['model']} did not converge on the final training partition")
    return fitted_pipeline(encoder, classifier), matrix.shape[1], [str(w.message) for w in caught]


def freeze_models(store, train, tuning, result_dir, jobs):
    """Finalize all three models using only CV results before evaluating any of them."""
    manifest_path = result_dir / "models.json"
    if manifest_path.exists():
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        if existing["cv_fingerprint"] != tuning["fingerprint"]:
            raise ValueError("The output already contains a different training run; choose a new result directory")
        for name in MODELS:
            trial = tuning["best_by_model"][name]
            row = existing["models"][name]
            if row["view"] != trial["view"] or row["params"] != trial["params"]:
                raise ValueError("Registered model selection differs from the training search")
            store.get_artifact(row["artifact_id"])
        return existing
    manifest = {
        "release": BALANCED_RELEASE, "bundle_sha256": BUNDLE_SHA256, "target_version": TARGET_VERSION,
        "feature_version": FEATURE_VERSION, "cv_fingerprint": tuning["fingerprint"],
        "seed": tuning["seed"], "classes": tuning["classes"], "training": counts(train.labels),
        "python": sys.version.split()[0],
        "packages": {pkg: importlib.metadata.version(pkg) for pkg in
                     ("numpy", "scipy", "scikit-learn", "joblib", "sqlglot", "threadpoolctl")},
        "models": {},
    }
    with tempfile.TemporaryDirectory(dir=LOCAL.parent) as temp:
        for name in MODELS:
            trial = tuning["best_by_model"][name]
            print(f"Final fit on train: {name}, {trial['view']}, {trial['params']}", flush=True)
            pipeline, width, notes = fit_on_train(train, trial, tuning["seed"], jobs)
            path = Path(temp) / (name + ".joblib")
            joblib.dump(pipeline, path, compress=3)
            artifact = store.register_artifact(path)
            restored = joblib.load(store.get_artifact(artifact))
            samples = train.inputs[:3]
            expected = pipeline.predict(samples).tolist()
            if restored.predict(samples).tolist() != expected or [predict_sql(restored, r["sql_text"]) for r in samples] != expected:
                raise ValueError(f"Single SQL or reloaded model predictions differ for {name}")
            manifest["models"][name] = {
                "artifact_id": artifact, "view": trial["view"], "params": trial["params"],
                "cv_macro_f1": trial["mean_macro_f1"], "classifier_classes": restored.classes_.tolist(),
                "matrix_columns": width, "warnings": notes,
            }
    save_json(manifest_path, manifest)
    return manifest


def write_predictions(parts, predictions, path):
    stream = io.StringIO(newline="")
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(["split", "sql_sha256", "group_id", "target_basis", "target_class", "most_frequent", *MODELS])
    for part in parts:
        values = predictions[part.split]
        for i, row in enumerate(part.labels):
            writer.writerow([part.split, row["sql_sha256"], row["group_id"], row["target_basis"], row["target_class"],
                             values["most_frequent"][i], *[values[name][i] for name in MODELS]])
    atomic_write(path, gzip.compress(stream.getvalue().encode(), mtime=0))


def score_training_fit(store, manifest, train, result_dir):
    """Measure the in-sample fit of the frozen models, separately from their OOF scores."""
    truth = [row["target_class"] for row in train.labels]
    metrics = {}
    with threadpool_limits(limits=1):
        for name in MODELS:
            pipe = joblib.load(store.get_artifact(manifest["models"][name]["artifact_id"]))
            metrics[name] = class_metrics(truth, pipe.predict(train.inputs).tolist())
    save_json(result_dir / "training_fit.json", {"cv_fingerprint": manifest["cv_fingerprint"], "models": metrics})


def evaluate_frozen(store, manifest, train, validation, diagnostic, tuning, result_dir, jobs):
    parts = (validation, diagnostic)
    majority = Counter(row["target_class"] for row in train.labels).most_common(1)[0][0]
    truth = {part.split: [row["target_class"] for row in part.labels] for part in parts}
    predictions = {part.split: {"most_frequent": [majority] * len(part.labels)} for part in parts}
    result = {"release": BALANCED_RELEASE, "target_version": TARGET_VERSION,
              "cv_fingerprint": tuning["fingerprint"], "splits": {}, "validation_ablation": {}}
    for part in parts:
        result["splits"][part.split] = {
            "counts": counts(part.labels), "excluded_ambiguous": part.excluded_ambiguous,
            "baseline": class_metrics(truth[part.split], predictions[part.split]["most_frequent"]), "models": {},
        }
    for name in MODELS:
        print(f"Evaluating frozen artifact: {name}", flush=True)
        pipeline = joblib.load(store.get_artifact(manifest["models"][name]["artifact_id"]))
        for part in parts:
            predicted = pipeline.predict(part.inputs).tolist()
            predictions[part.split][name] = predicted
            result["splits"][part.split]["models"][name] = evaluate_partition(
                train, part, predicted, predict_rows=pipeline.predict)
        trial = tuning["best_by_model"][name]
        ablated, width, notes = fit_on_train(train, trial, tuning["seed"], jobs, exclude_format=True)
        ablated_predicted = ablated.predict(validation.inputs).tolist()
        scores = class_metrics(truth["validation"], ablated_predicted)
        result["validation_ablation"][name] = {**scores, "matrix_columns": width, "warnings": notes}
    write_predictions(parts, predictions, result_dir / "predictions.csv.gz")
    save_json(result_dir / "evaluation.json", result)


def train_and_evaluate(store, args):
    train, validation = load_development(store)
    tuning = run_tuning(train, LOCAL, seed=42, jobs=args.jobs)
    if any(warning["type"] == "ConvergenceWarning" for trial in tuning["trials"] for warning in trial["warnings"]):
        raise ValueError("The search still contains unconverged fits; resolve them before freezing the models")
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = freeze_models(store, train, tuning, args.output, args.jobs)
    score_training_fit(store, manifest, train, args.output)
    save_json(args.output / "tuning.json", tuning)
    review_path = LOCAL / "convergence_review.json"
    if review_path.is_file():
        review = json.loads(review_path.read_text(encoding="utf-8"))
        if review["new_fingerprint"] == tuning["fingerprint"]:
            save_json(args.output / review_path.name, review)
    atomic_write(args.output / "oof_predictions.csv.gz",
                 gzip.compress((LOCAL / "oof_predictions.csv").read_bytes(), mtime=0))
    diagnostic = load_open_diagnostic(store, train, validation)
    with threadpool_limits(limits=1):
        evaluate_frozen(store, manifest, train, validation, diagnostic, tuning, args.output, args.jobs)
    from report_mysql_ml_v3 import render_report
    render_report(args.output)
    print(f"Evaluation completed: {args.output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("train")
    run.add_argument("--jobs", type=int, default=3, choices=range(1, 5))
    run.add_argument("--output", type=Path, default=RESULT)
    predict = commands.add_parser("predict", help="Classify one SQL string or UTF-8 input from stdin")
    predict.add_argument("model", choices=MODELS)
    predict.add_argument("--sql")
    predict.add_argument("--manifest", type=Path, default=RESULT / "models.json")
    args = parser.parse_args()
    if args.command == "train":
        store = Storage()
        # A session lock prevents two publishers from replacing the same result set.
        with store.connect(autocommit=True) as lock:
            acquired = lock.execute(
                "SELECT pg_try_advisory_lock(hashtextextended(%s, 0)) AS locked",
                ("nirs:mysql-ml:" + str(args.output.resolve()),),
            ).fetchone()
            if not acquired["locked"]:
                raise SystemExit("Another training process is already publishing this result directory")
            train_and_evaluate(store, args)
    else:
        manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
        model = joblib.load(Storage().get_artifact(manifest["models"][args.model]["artifact_id"]))
        sql = args.sql if args.sql is not None else sys.stdin.buffer.read().decode("utf-8-sig")
        print(predict_sql(model, sql))


if __name__ == "__main__":
    main()
