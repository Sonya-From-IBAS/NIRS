"""Fit the first-stage MySQL classifiers and evaluate their binary predictions."""
import csv
import gzip
import hashlib
import io
import warnings

import joblib
import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import f1_score
from sklearn.naive_bayes import MultinomialNB
from threadpoolctl import threadpool_limits

from mysql_cascade_training_data import OOF, load_cascade_partition
from mysql_ml_data import BALANCED_RELEASE, BUNDLE_SHA256, TARGET_VERSION, training_folds
from mysql_ml_pipeline import fitted_pipeline, make_classifier, make_preprocessor
from mysql_ml_tuning import atomic_write
from report_mysql_binary import plot_early_legit, render_binary, summarize_binary
from report_mysql_ml_v3 import number, percent, table
from storage import ROOT, file_hash
from train_mysql_ml import save_json


OUT = ROOT / "results/mysql_binary_v3"
ARTIFACTS = ROOT / ".local/mysql_binary_v3"
LABELS = ("legit", "non_legit")
MODELS = {"linear_svc": "LinearSVC", "multinomial_nb": "Multinomial Naive Bayes"}
VIEWS = {"tfidf": "TF-IDF", "structure_tfidf": "Структура + TF-IDF"}
PARAMETERS = {"linear_svc": "C", "multinomial_nb": "alpha"}
VALUES = (0.1, 1.0, 10.0)
SEED = 42


def binary_targets(partition):
    return np.asarray(["legit" if row["target_class"] == "legit" else "non_legit" for row in partition.labels])


def make_encoder(view):
    combined = make_preprocessor("structure_tfidf")
    return dict(combined.transformer_list)["text"] if view == "tfidf" else combined


def make_candidate_classifier(name, value):
    if name == "linear_svc":
        return make_classifier(name, {"C": value}, seed=SEED)
    return MultinomialNB(alpha=value)


def binary_predictions(classifier, matrix):
    if tuple(classifier.classes_) != LABELS:
        raise ValueError(f"Unexpected binary labels: {classifier.classes_}")
    labels = classifier.predict(matrix)
    if isinstance(classifier, MultinomialNB):
        legit_scores = classifier.predict_proba(matrix)[:, 0]
    else:
        # A positive sklearn binary margin supports classes_[1], which is non_legit.
        legit_scores = -classifier.decision_function(matrix)
    if not np.isfinite(legit_scores).all():
        raise ValueError("Non-finite binary scores")
    return labels, legit_scores


def prediction_rows(partition, labels, scores, fold_ids):
    return [
        {"sql_sha256": row["sql_sha256"], "group_id": row["group_id"], "target_class": row["target_class"],
         "fold": fold, "model_label": str(label), "legit_score": float(score)}
        for row, fold, label, score in zip(partition.labels, fold_ids, labels, scores, strict=True)
    ]


def fit_on_folds(train, truth, folds):
    keys = [(name, view, value) for name in MODELS for view in VIEWS for value in VALUES]
    labels = {key: np.full(len(truth), "", dtype="<U9") for key in keys}
    margins = {key: np.full(len(truth), np.nan) for key in keys}
    scores = {key: [] for key in keys}
    fold_ids = np.zeros(len(truth), dtype=int)
    for fold_id, (fit, held) in enumerate(folds, start=1):
        fold_ids[held] = fold_id
        fit_inputs = [train.inputs[i] for i in fit]
        held_inputs = [train.inputs[i] for i in held]
        for view in VIEWS:
            encoder = make_encoder(view)
            fit_matrix = encoder.fit_transform(fit_inputs)
            held_matrix = encoder.transform(held_inputs)
            for name in MODELS:
                for value in VALUES:
                    key = name, view, value
                    model = make_candidate_classifier(name, value).fit(fit_matrix, truth[fit])
                    labels[key][held], margins[key][held] = binary_predictions(model, held_matrix)
                    scores[key].append(float(f1_score(truth[held], labels[key][held], labels=LABELS, average="macro")))
        print(f"Fold {fold_id}: {len(held)} out-of-fold predictions per candidate", flush=True)
    if not fold_ids.all():
        raise ValueError("An input did not belong to a held-out fold")
    tuning = [{"model": name, "view": view, "params": {PARAMETERS[name]: value},
               "fold_macro_f1": scores[name, view, value], "mean_macro_f1": float(np.mean(scores[name, view, value]))}
              for name, view, value in keys]
    predictions = {}
    winners = {}
    for name in MODELS:
        config = max((candidate for candidate in tuning if candidate["model"] == name),
                     key=lambda candidate: candidate["mean_macro_f1"])
        key = name, config["view"], config["params"][PARAMETERS[name]]
        winners[name] = config
        predictions[name] = prediction_rows(train, labels[key], margins[key], fold_ids.tolist())
    return tuning, winners, predictions


def fit_final(train_inputs, truth, config, *, artifact_dir=ARTIFACTS):
    name = config["model"]
    value = config["params"][PARAMETERS[name]]
    pipeline = fitted_pipeline(make_encoder(config["view"]), make_candidate_classifier(name, value)).fit(train_inputs, truth)
    return save_fitted_pipeline(pipeline, artifact_dir, name)


def save_fitted_pipeline(pipeline, artifact_dir, name):
    buffer = io.BytesIO()
    joblib.dump(pipeline, buffer, compress=3)
    data = buffer.getvalue()
    digest = hashlib.sha256(data).hexdigest()
    artifact_dir.mkdir(parents=True, exist_ok=True)
    path = artifact_dir / f"{name}-{digest}.joblib"
    atomic_write(path, data)
    if file_hash(path) != digest:
        raise ValueError(f"Saved {name} has an unexpected checksum")
    return joblib.load(path), {"sha256": digest, "path": path.relative_to(ROOT).as_posix()}


def save_predictions(path, predictions):
    stream = io.StringIO(newline="")
    columns = ["split", "model", "sql_sha256", "group_id", "target_class", "fold", "model_label", "legit_score"]
    writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    for split, by_model in predictions.items():
        for name, rows in by_model.items():
            writer.writerows(dict(row, split=split, model=name) for row in rows)
    atomic_write(path, gzip.compress(stream.getvalue().encode(), compresslevel=3, mtime=0))


def render(summary, oof_metrics):
    selected, validation = [], []
    for name, model in summary["models"].items():
        config = model["configuration"]
        selected.append([MODELS[name], VIEWS[config["view"]], str(config["params"]),
                         number(config["mean_macro_f1"], 4)])
        metrics = model["validation"]
        missed, recognized = metrics["confusion_matrix"][1]
        validation.append([MODELS[name], number(metrics["macro_f1"], 4), percent(metrics["balanced_accuracy"]),
                           percent(metrics["fpr_legit"]), f"{missed}/{missed + recognized}",
                           *(f"{row['missed']}/{row['support']}" for row in metrics["misses_by_class"].values())])
    return "\n\n".join([
        "# Бинарная ступень детектора MySQL",
        "Задача делит запросы на `legit` и `non_legit`. Во вторую группу входят `sqli`, `privilege`, "
        "`exfiltration` и `obfuscated`. Исходные пять меток сохранены в прогнозах для разбора пропусков.",
        "На 11 194 обучающих SQL сравнили 12 настроек в трёх групповых фолдах. Для каждого алгоритма сравнили "
        "маскированный токенный TF-IDF и тот же TF-IDF со структурными признаками. У LinearSVC перебрали "
        "`C` 0,1 / 1 / 10, у Байеса — `alpha` 0,1 / 1 / 10. Преобразования признаков обучались внутри "
        "каждого фолда. Выбрали максимальный средний бинарный macro-F1 по фолдам.",
        table(["Модель", "Представление", "Настройка", "Средний macro-F1"], selected),
        "Оценка `legit_score` растёт в сторону `legit`. Для LinearSVC это оценка разделяющей функции "
        "со знаком в сторону `legit`, для Байеса — оценка `P(legit)`. Вероятности Байеса отдельно не калибровались.",
        render_binary(oof_metrics).strip(),
        "Фолды использованы для выбора настроек и анализа уверенности. График описывает пороги на этих прогнозах. "
        "Выбор рабочего порога запланирован после проверки обеих ML-ступеней. "
        "[Разбиение и ограничения оценки](../../MYSQL_DETECTOR_PLAN.md#51-данные-и-протокол-проверки)",
        "## Проверка на 1 591 валидационном SQL",
        "С выбранными настройками обучили обе модели на всех 11 194 SQL. На валидации использовали "
        "стандартное бинарное решение каждой модели.",
        table(["Модель", "Macro-F1", "Balanced accuracy", "Ложные тревоги на legit", "Нештатные как legit",
               "SQLi", "Привилегии", "Эксфильтрация", "Обфускация"], validation),
        "Подробные метрики по классам, параметры и контрольные суммы артефактов доступны в [summary.json](summary.json). "
        "Все оценки и бинарные прогнозы сохранены в [predictions.csv.gz](predictions.csv.gz). "
        "Для воспроизведения запустите `python src/train_mysql_binary.py` из корня проекта.",
    ]) + "\n"


def main():
    train = load_cascade_partition("train")
    folds = training_folds(train)
    truth = binary_targets(train)
    OUT.mkdir(parents=True, exist_ok=True)
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=1), warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        tuning, winners, oof = fit_on_folds(train, truth, folds)
        fitted = {name: fit_final(train.inputs, truth, config) for name, config in winners.items()}

    validation = load_cascade_partition("validation")
    for key in ("sql_sha256", "group_id"):
        if {row[key] for row in train.labels} & {row[key] for row in validation.labels}:
            raise ValueError(f"{key} crosses training and validation")
    held = {}
    for name, (pipeline, _) in fitted.items():
        labels, scores = binary_predictions(pipeline.named_steps["classifier"],
                                            pipeline.named_steps["features"].transform(validation.inputs))
        held[name] = prediction_rows(validation, labels, scores, [None] * len(validation.inputs))
    oof_metrics = {name: summarize_binary(rows) for name, rows in oof.items()}
    validation_metrics = {name: summarize_binary(rows) for name, rows in held.items()}
    plot = plot_early_legit(oof_metrics)
    for metrics in (*oof_metrics.values(), *validation_metrics.values()):
        metrics["early_legit"].pop("curve")
    summary = {
        "release": BALANCED_RELEASE, "target_version": TARGET_VERSION, "bundle_sha256": BUNDLE_SHA256,
        "fold_membership_sha256": file_hash(OOF), "seed": SEED, "train_rows": len(truth),
        "held_fold_rows": [len(held_ids) for _, held_ids in folds], "validation_rows": len(validation.inputs),
        "tuning": tuning,
        "models": {name: {"configuration": winners[name], "artifact": fitted[name][1],
                          "out_of_fold": oof_metrics[name], "validation": validation_metrics[name]} for name in MODELS},
    }
    save_json(OUT / "summary.json", summary)
    save_predictions(OUT / "predictions.csv.gz", {"out_of_fold": oof, "validation": held})
    atomic_write(OUT / "early_legit.png", plot)
    atomic_write(OUT / "README.md", render(summary, oof_metrics).encode())
    for name in MODELS:
        print(name, winners[name], "validation macro-F1", validation_metrics[name]["macro_f1"], flush=True)


if __name__ == "__main__":
    main()
