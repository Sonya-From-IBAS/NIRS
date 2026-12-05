"""Train-only mechanism probe on four batches of the same synthetic presentation workflow.

The five designed cases repeat in each batch. This tests whether model families can
use an observed component outcome. It does not estimate transfer to other operations
or the quality of the released five-class detectors.
"""
from collections import Counter, defaultdict

from ml_models import new_classifier


PARAMETERS = {
    "LogisticRegression": {"C": 0.2, "class_weight": "balanced"},
    "LinearSVC": {"C": 1.0, "class_weight": "balanced"},
    "RandomForest": {"class_weight": "balanced", "max_depth": 24, "min_samples_leaf": 2,
                     "n_estimators": 128},
}
LABELS = ("legit", "privilege", "obfuscated")
KNOWN_EVIDENCE = ("approved_edit", "unapproved_edit", "component_fault")
ARMS = ("baseline", "with_evidence", "withheld_at_inference")
# Label counts check reference composition without assuming the observed sensor
# outcome is correct. Missing/swapped evidence is an input to score.
EXPECTED_REFERENCE_COUNTS = {(False, "legit"): 2, (True, "privilege"): 2, (True, "obfuscated"): 1}


def _batches(rows, ids, *, controls):
    batches = defaultdict(list)
    for row in rows:
        for field in ("id", "group"):
            if not isinstance(row.get(field), str) or not row[field].strip():
                raise ValueError(f"Missing probe {field}")
        if row["id"] in ids:
            raise ValueError("Duplicate probe event ID")
        ids.add(row["id"])
        if type(row.get("outside_mandate")) is not bool:
            raise ValueError("Expected an observed boolean mandate result")
        if row.get("evidence") not in (*KNOWN_EVIDENCE, "unknown") or row.get("target") not in LABELS:
            raise ValueError("Unsupported probe observation or target")
        if row.get("reference_component_fault") is not None and type(row["reference_component_fault"]) is not bool:
            raise ValueError("The reference fault status must be boolean or unavailable")
        batches[row["group"]].append(row)
    if not controls:
        return batches
    if len(batches) != 4:
        raise ValueError("Expected four distinct actor/object work batches")
    for batch in batches.values():
        counts = Counter((r["outside_mandate"], r["target"]) for r in batch)
        if counts != EXPECTED_REFERENCE_COUNTS:
            raise ValueError("Incorrect reference composition in control batch")
        batch.sort(key=lambda r: r["id"])
    return batches


def _matrix(rows, show_evidence):
    # The field is missing from every final presentation. An unavailable outcome
    # matches no known category. No label, raw ID or batch name enters the model.
    return [[int(row["outside_mandate"]), 1,
             *(int(show_evidence and row["evidence"] == kind) for kind in KNOWN_EVIDENCE)]
            for row in rows]


def _summarize(predictions):
    by_class = {}
    for label in LABELS:
        answers = [pred for row, pred in predictions if row["target"] == label]
        by_class[label] = {"total": len(answers), "correct": answers.count(label),
                           "predicted": sum(pred == label for _, pred in predictions)}
    # Fault status is independently adjudicated. When it is missing, its count is
    # explicit. The observed component outcome is never used as its own reference.
    faults = [(row, pred) for row, pred in predictions if row.get("reference_component_fault") is True]
    denied_faults = [pred for row, pred in faults if row["outside_mandate"]]
    return {"total": len(predictions), "correct": sum(c["correct"] for c in by_class.values()),
            "by_class": by_class, "faults": len(faults),
            "faults_called_obfuscated": sum(pred == "obfuscated" for _, pred in faults),
            "unknown_reference_fault_status": sum(row.get("reference_component_fault") is None
                                                  for row, _ in predictions),
            "denied_faults": len(denied_faults),
            "denied_faults_called_obfuscated": denied_faults.count("obfuscated")}


def evaluate_probe(rows, challenge_rows=()):
    """Compare fixed classifiers with, without, and after withholding the same evidence.

    The clear-evidence fit is reused for withheld inference. Unknown means the three
    observed outcome indicators are zero; its class prediction is the model's own.
    Optional challenges carry independently assigned labels. They use the fit
    for their held-out batch and never enter training, including other folds.
    """
    ids = set()
    batches = _batches(rows, ids, controls=True)
    challenges = _batches(challenge_rows, ids, controls=False)
    groups = sorted(batches)
    if challenges and challenges.keys() != batches.keys():
        raise ValueError("Challenges must cover the same held-out batches as the controls")
    scores = {}
    for method, parameters in PARAMETERS.items():
        predictions = {arm: {"controls": [], "challenge": []} for arm in ARMS}
        for held_out in groups:
            train = [row for group in groups if group != held_out for row in batches[group]]
            targets = [row["target"] for row in train]
            for show in (False, True):
                model = new_classifier(method, parameters).fit(_matrix(train, show), targets)
                arm = "with_evidence" if show else "baseline"
                for cohort, test in (("controls", batches[held_out]), ("challenge", challenges.get(held_out, []))):
                    if not test:
                        continue
                    decisions = model.predict(_matrix(test, show)).tolist()
                    predictions[arm][cohort].extend(zip(test, decisions, strict=True))
                    if show:
                        hidden = model.predict(_matrix(test, False)).tolist()
                        predictions["withheld_at_inference"][cohort].extend(zip(test, hidden, strict=True))
        scores[method] = {arm: {**_summarize(parts["controls"]), "challenge": _summarize(parts["challenge"])}
                          for arm, parts in predictions.items()}
    return {"scope": "Single synthetic training operation; five designed cases repeat in each batch. "
                     "These are mechanism checks, not transfer or five-class detector metrics.",
            "folds": len(groups), "rows": sum(map(len, batches.values())),
            "challenge_rows": sum(map(len, challenges.values())),
            "split": "leave one actor/object work batch out", "parameters": PARAMETERS.copy(),
            "withheld_evidence": "unknown (all outcome indicators zero); same fitted evidence model",
            "models": scores}
