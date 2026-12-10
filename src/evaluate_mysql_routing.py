"""Fit confidence thresholds from saved OOF scores and replay Kimi few-shot on validation."""

import csv
import gzip
import json
from math import isclose, isfinite

from mysql_cascade_training_data import OOF
from mysql_ml_data import BALANCED_RELEASE, BUNDLE_SHA256, TARGET_VERSION
from mysql_ml_evaluation import CLASSES, class_metrics
from mysql_ml_tuning import atomic_write
from mysql_routing_kimi_archive import load_kimi_300
from mysql_routing_thresholds import MODES, SCORES, route, select_policy
from report_mysql_llm_pilot import _score
from report_mysql_llm_validation import enrich
from report_mysql_routing_thresholds import render
from storage import ROOT, file_hash
from train_mysql_five_class import OUT as ML_DIR, KEYS, PRIOR, SCORE_KEYS
from train_mysql_ml import save_json


OUT = ROOT / "results/mysql_routing_v3"
BUDGETS = (5, 10, 20)
REFERENCE_BUDGET = 10
PREDICTIONS = ML_DIR / "predictions.csv.gz"
SCORE_COLUMNS = (*SCORE_KEYS, "best_score", "second_score", "top2_gap")


def load_predictions():
    manifest = json.loads((ML_DIR / "summary.json").read_bytes())
    if (manifest["release"], manifest["target_version"], manifest["bundle_sha256"],
            manifest["fold_membership_sha256"], manifest["prior_predictions_sha256"], manifest["classes"]) != (
            BALANCED_RELEASE, TARGET_VERSION, BUNDLE_SHA256, file_hash(OOF), file_hash(PRIOR), list(CLASSES)):
        raise ValueError("The direct ML scores refer to a different release or fold assignment")
    models = manifest["models"]
    reference = {}
    with gzip.open(PRIOR, "rt", encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            key = row["model"], row["split"], row["sql_sha256"]
            if key in reference:
                raise ValueError("Duplicate reference prediction")
            reference[key] = row
    data = {model: {"out_of_fold": [], "validation": []} for model in models}
    with gzip.open(PREDICTIONS, "rt", encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            key = row["model"], row["split"], row["sql_sha256"]
            ref = reference.pop(key)
            if any(row[field] != ref[field] for field in ("target_class", "group_id", "fold")):
                raise ValueError("Prediction does not match the frozen evaluation population")
            row.update({field: float(row[field]) for field in SCORE_COLUMNS})
            all_scores = sorted(row[field] for field in SCORE_KEYS)
            if (not all(isfinite(row[field]) for field in SCORE_COLUMNS)
                    or row["predicted"] == row["second_class"]
                    or row["best_score"] != row["score_" + row["predicted"]] or row["best_score"] != all_scores[-1]
                    or row["second_score"] != row["score_" + row["second_class"]] or row["second_score"] != all_scores[-2]
                    or not isclose(row["top2_gap"], row["best_score"] - row["second_score"], abs_tol=1e-14)):
                raise ValueError("The first and second classes differ from the stored ML scores")
            data[row["model"]][row["split"]].append(row)
    if reference:
        raise ValueError("The ML score archive does not cover the expected population")
    for model, splits in data.items():
        if any(metrics(rows) != models[model][split] for split, rows in splits.items()):
            raise ValueError("The ML scores do not reproduce the published metrics")
    return manifest, data


def metrics(rows):
    return class_metrics([row["target_class"] for row in rows], [row["predicted"] for row in rows])


def routing_stats(rows, selection):
    flags = list(zip(rows, selection, strict=True))
    wrong = [(row, sent) for row, sent in flags if row["predicted"] != row["target_class"]]
    accepted = [(row, sent) for row, sent in flags if row["predicted"] == "legit"]
    false_legit = [(row, sent) for row, sent in accepted if row["target_class"] != "legit"]
    routed = sum(selection)
    by_class = {}
    for label in CLASSES[1:]:
        misses = [sent for row, sent in false_legit if row["target_class"] == label]
        by_class[label] = {"errors": len(misses), "routed": sum(misses)}
    return {"rows": len(rows), "routed": routed, "routed_fraction": routed / len(rows),
            "errors": len(wrong), "captured_errors": sum(sent for _, sent in wrong),
            "false_legit": len(false_legit), "captured_false_legit": sum(sent for _, sent in false_legit),
            "accepted_legit": sum(not sent for _, sent in accepted),
            "incorrect_accepted_legit": sum(not sent for _, sent in false_legit), "false_legit_by_class": by_class}


def align_kimi(validation, archive):
    validation_by_id = {row["sql_sha256"]: row for row in validation}
    matched = [validation_by_id[row["sql_sha256"]] for row in archive]
    for row, receipt in zip(matched, archive, strict=True):
        if (row["group_id"], row["target_class"]) != (receipt["group_id"], receipt["expected"]):
            raise ValueError("ML prediction and Kimi receipt differ in group or reference")
    return matched


def replay_selection(rows, archive, selection):
    final = []
    fixed = introduced = fallback = 0
    tokens = []
    for row, receipt, sent in zip(rows, archive, selection, strict=True):
        local, truth = row["predicted"], row["target_class"]
        label = receipt["label"] if sent else None
        outcome = label if label is not None else local
        fixed += local != truth and outcome == truth
        introduced += local == truth and outcome != truth
        fallback += sent and label is None
        if sent:
            tokens.append(receipt["total_tokens"])
        final.append(outcome)
    return final, {
        "routing": routing_stats(rows, selection), "metrics": class_metrics([r["target_class"] for r in rows], final),
        "fixed": fixed, "introduced": introduced, "fallback": fallback,
        "total_tokens": sum(tokens) if None not in tokens else None,
    }


def replay(policy, rows, archive, decisions):
    selection = [route(policy, row) for row in rows]
    final, result = replay_selection(rows, archive, selection)
    for decision, sent, outcome in zip(decisions, selection, final, strict=True):
        decision["budgets"][str(policy["budget_percent"])] = {"routed": sent, "final_label": outcome}
    return result


def evaluate_model(splits, archive, decisions):
    train, validation = splits["out_of_fold"], splits["validation"]
    subset = align_kimi(validation, archive)
    budgets = {}
    for budget in BUDGETS:
        alternatives = []
        for mode in MODES:
            for score in SCORES:
                policy = select_policy(train, score, mode, budget)
                stats = routing_stats(train, [route(policy, row) for row in train])
                if (stats["routed"], stats["captured_errors"], stats["captured_false_legit"]) != (
                        policy["routed_rows"], policy["routed_errors"], policy["routed_false_legit"]):
                    raise ValueError("The threshold does not reproduce the chosen OOF routing")
                alternatives.append({"policy": policy, "out_of_fold": stats})
        selected = max((candidate for candidate in alternatives if candidate["policy"]["mode"] == "by_predicted"),
                       key=lambda c: (c["policy"]["routed_errors"], c["policy"]["routed_false_legit"],
                                      -c["policy"]["routed_rows"]))
        policy = selected["policy"]
        budgets[str(budget)] = {
            **selected, "validation": routing_stats(validation, [route(policy, row) for row in validation]),
            "kimi300": replay(policy, subset, archive, decisions), "alternatives": alternatives,
        }
    return {"baseline": {**{split: metrics(rows) for split, rows in splits.items()}, "kimi300": metrics(subset)},
            "budgets": budgets}


def main():
    manifest, models = load_predictions()
    archive = load_kimi_300()
    archived_tokens = [row["total_tokens"] for row in archive]
    original_kimi = _score([
        {"expected": row["expected"], "label": row["label"], "elapsed_s": row["elapsed_s"],
         "status": "ok" if row["label"] is not None else "invalid_response"}
        for row in archive
    ])
    kimi_fields = ("correct", "accuracy", "macro_f1", "per_class", "confusion_matrix")
    summary = {
        "release": manifest["release"], "prediction_sha256": file_hash(PREDICTIONS),
        "fold_membership_sha256": manifest["fold_membership_sha256"],
        "training_rows": manifest["training_rows"], "validation_rows": manifest["validation_rows"],
        "replay_rows": len(archive), "reference_budget": REFERENCE_BUDGET, "budgets": list(BUDGETS),
        "kimi_only": {"metrics": enrich({"rows": len(archive), **{key: original_kimi[key] for key in kimi_fields}}),
                      "total_tokens": sum(archived_tokens) if None not in archived_tokens else None},
        "models": {},
    }
    decisions = []
    for model, splits in models.items():
        cohort = align_kimi(splits["validation"], archive)
        model_decisions = [{**{key: row[key] for key in (*KEYS, "predicted", *SCORES)},
                            "id": index, "model": model, "kimi": kimi["label"], "budgets": {}}
                           for index, (row, kimi) in enumerate(zip(cohort, archive, strict=True), start=1)]
        fitted = manifest["models"][model]
        summary["models"][model] = {"score_type": fitted["score_type"],
                                    "artifact_sha256": fitted["artifact"]["sha256"],
                                    **evaluate_model(splits, archive, model_decisions)}
        decisions.extend(model_decisions)
    OUT.mkdir(parents=True, exist_ok=True)
    save_json(OUT / "summary.json", summary)
    atomic_write(OUT / "decisions_300.jsonl", "".join(json.dumps(row, allow_nan=False) + "\n" for row in decisions).encode())
    atomic_write(OUT / "README.md", render(summary).encode())


if __name__ == "__main__":
    main()
