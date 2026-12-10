"""Compare direct and hierarchical five-class predictions at the binary decision boundary."""

from mysql_ml_evaluation import CLASSES, class_metrics


TYPE_CLASSES = tuple(label for label in CLASSES if label != "legit")
TYPE_INDICES = tuple(CLASSES.index(label) for label in TYPE_CLASSES)


def hierarchy_label(binary_label, type_label):
    """Keep the first-stage legit result or pass through the chosen type."""
    if binary_label not in ("legit", "non_legit") or type_label not in TYPE_CLASSES:
        raise ValueError("Unexpected binary or type-stage label")
    return "legit" if binary_label == "legit" else type_label


def _conditional_type_metrics(truth, predicted):
    """Assess the four-type classifier on every reference non-legit row."""
    indices = [index for index, target in enumerate(truth) if target != "legit"]
    score = class_metrics([truth[i] for i in indices], [predicted[i] for i in indices])
    per_class = {label: score["per_class"][label] for label in TYPE_CLASSES}
    return {
        "rows": score["rows"],
        "correct": score["correct"],
        "accuracy": score["accuracy"],
        "classes": list(TYPE_CLASSES),
        "confusion_matrix": [[score["confusion_matrix"][i][j] for j in TYPE_INDICES] for i in TYPE_INDICES],
        "per_class": per_class,
        "macro_f1": sum(row["f1"] or 0 for row in per_class.values()) / len(TYPE_CLASSES) if indices else None,
    }


def summarize_type_chain(rows):
    """Score the flat model, the deployed ordering of stages and the type model in isolation."""
    rows = list(rows)
    if not rows:
        raise ValueError("Expected predictions for at least one SQL")
    truth = [row["target_class"] for row in rows]
    binary = [row["binary_label"] for row in rows]
    types = [row["type_label"] for row in rows]
    flat = [row["flat_label"] for row in rows]
    flat_metrics = class_metrics(truth, flat)
    hierarchy = [hierarchy_label(gate, kind) for gate, kind in zip(binary, types, strict=True)]
    hierarchy_metrics = class_metrics(truth, hierarchy)

    by_type = {}
    for label, i in zip(TYPE_CLASSES, TYPE_INDICES, strict=True):
        counts = hierarchy_metrics["confusion_matrix"][i]
        support, misses, correct = sum(counts), counts[CLASSES.index("legit")], counts[i]
        by_type[label] = {
            "support": support, "binary_miss": misses, "wrong_type": support - misses - correct,
            "correct": correct,
        }
    return {
        "flat": flat_metrics,
        "hierarchy": hierarchy_metrics,
        "conditional_types": _conditional_type_metrics(truth, types),
        "errors": {
            "binary_missed_non_legit": sum(row["binary_miss"] for row in by_type.values()),
            "binary_false_alarm": hierarchy_metrics["legit_false_positives"],
            "wrong_type_after_gate": sum(row["wrong_type"] for row in by_type.values()),
            "by_type": by_type,
        },
    }
