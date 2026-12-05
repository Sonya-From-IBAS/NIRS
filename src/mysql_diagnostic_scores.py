"""Score the four represented classes of the independently held MySQL cohort."""
import hashlib
import json
from collections import Counter, defaultdict
from collections.abc import Mapping

from evaluation_metrics import classification_report


LABELS = ("legit", "sqli", "privilege", "exfiltration", "obfuscated")
MEASURED = ("legit", "privilege", "exfiltration", "obfuscated")
INDEX = {label: i for i, label in enumerate(LABELS)}
TRACE_OPERATIONS = {
    ("metrology_intercomparison", "release_interlaboratory_statement"): "O13",
    ("payment_duty_registry", "review_scoped_duty_assignment"): "O14",
}


def _input_key(event):
    raw = event["input"]
    if not isinstance(raw, dict) or set(raw) & {"reference", "witness", "target", "supported_tags"}:
        raise ValueError("Expected the raw detector input without scoring references")
    expected_family = TRACE_OPERATIONS.get((raw["application"], raw["operation"]))
    if expected_family is not None:
        if event["reference"]["family"] != expected_family:
            raise ValueError("Trace-bearing operation has an unexpected source family")
        # These exact two fields are documented copies of the event ID. The
        # request, field IDs, timestamps and all other source values are retained.
        raw = dict(raw)
        for field in ("presentation", "service_log"):
            part = raw[field]
            if field == "service_log" and part is None:
                continue
            if not isinstance(part, dict) or part.get("trace_id") != event["id"]:
                raise ValueError("Unverified event correlation ID in source observation")
            raw[field] = {k:v for k,v in part.items() if k != "trace_id"}
    content = json.dumps(raw, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def classification_metrics(rows):
    """Aggregate (strict reference, predicted class, supported reference labels) tuples."""
    truth = [INDEX[y] for y, _, _ in rows]
    predicted = [INDEX[p] for _, p, _ in rows]
    data = classification_report(truth, predicted, label_space="legacy_five_class")["successful_decision_metrics"]
    matrix = data["confusion_matrix"]
    counts = data["collapsed_binary_counts"]
    by_class = {}
    for label in LABELS:
        metrics = dict(data["per_class"][str(INDEX[label])])
        selected = [(actual, p, tags) for actual, p, tags in rows if actual == label]
        metrics["supported_correct"] = sum(p in tags for _, p, tags in selected)
        if not metrics["support"]:
            metrics["f1"] = None
        metrics["supported_recall"] = metrics["supported_correct"] / len(selected) if selected else None
        by_class[label] = metrics
    available = [by_class[label]["f1"] for label in MEASURED if by_class[label]["support"]]
    mean = sum(available) / len(available) if available else None
    n = len(rows)
    strict_correct = sum(y == p for y, p, _ in rows)
    supported_correct = sum(p in tags for _, p, tags in rows)
    return {
        "rows": n, "strict_correct": strict_correct, "supported_correct": supported_correct,
        "strict_accuracy": strict_correct / n if n else None,
        "supported_accuracy": supported_correct / n if n else None,
        "macro_f1": mean if len(available) == len(MEASURED) else None, "macro_f1_present": mean,
        "false_alarms": counts["fp"], "legitimate_rows": counts["tn"] + counts["fp"],
        "fpr": data["false_positive_rate"], "binary_attack_recall": data["attack_recall"],
        "binary_confusion": counts, "by_class": by_class,
        "confusion": {label:dict(zip(LABELS, row, strict=True)) for label, row in zip(LABELS, matrix, strict=True)},
    }


def score_predictions(events, predictions_by_id):
    """Score one frozen deterministic model. All sets of supported labels come from the reference."""
    events = list(events)
    ids = {e["id"] for e in events}
    if (not events or len(ids) != len(events) or not isinstance(predictions_by_id, Mapping)
            or set(predictions_by_id) != ids):
        raise ValueError("Expected exactly one prediction per unique diagnostic event")
    keys, rows = [], []
    truth_by_input, decision_by_input = defaultdict(Counter), {}
    operations, levels = defaultdict(list), defaultdict(list)
    for event in events:
        truth, pred = event["target"], predictions_by_id[event["id"]]
        tags = event["reference"]["supported_tags"]
        if truth not in MEASURED or pred not in LABELS:
            raise ValueError("Unsupported diagnostic reference or prediction")
        if (not isinstance(tags, (list, tuple)) or truth not in tags or len(set(tags)) != len(tags)
                or not set(tags) <= set(MEASURED)):
            raise ValueError("Invalid supported reference labels")
        key = _input_key(event)
        if decision_by_input.setdefault(key, pred) != pred:
            raise ValueError("Deterministic model disagrees on identical observable inputs")
        truth_by_input[key][truth] += 1
        keys.append(key)
        row = (truth, pred, frozenset(tags))
        rows.append(row)
        raw = event["input"]
        operations[(raw["application"], raw["operation"])].append(row)
        levels[event["reference"]["level"]].append(row)
    conflicting = {key for key, counts in truth_by_input.items() if len(counts) > 1}
    slices = {"ambiguous": [], "distinguishable": []}
    for key, row in zip(keys, rows, strict=True):
        slices["ambiguous" if key in conflicting else "distinguishable"].append(row)
    ceiling = sum(max(counts.values()) for counts in truth_by_input.values())
    return {
        "overall": classification_metrics(rows),
        "by_operation": {f"{app}/{op}":classification_metrics(subset) for (app, op), subset in sorted(operations.items())},
        "by_difficulty": {lev:classification_metrics(subset) for lev, subset in sorted(levels.items())},
        "by_identifiability": {name:classification_metrics(subset) for name, subset in slices.items()},
        "identifiability": {"distinct_observable_inputs": len(truth_by_input),
                            "conflicting_inputs": len(conflicting), "ambiguous_rows": len(slices["ambiguous"]),
                            "distinguishable_rows": len(slices["distinguishable"]),
                            "strict_correct_ceiling": ceiling, "strict_accuracy_ceiling": ceiling / len(rows)},
        "definitions": {
            "macro_f1": "Unweighted mean of strict F1 for legit, privilege, exfiltration and obfuscated; null if any lacks reference support in the slice.",
            "macro_f1_present": "Unweighted mean of strict F1 over reference classes present in this slice.",
            "confusion": "Rows are strict reference classes. Columns are predictions, including sqli.",
            "supported_accuracy": "Fraction of predictions in the recorded set of admissible labels for that event.",
            "distinguishable": "No conflicting strict label for the same complete observable input within this cohort. This does not establish real-world identifiability.",
        },
    }
