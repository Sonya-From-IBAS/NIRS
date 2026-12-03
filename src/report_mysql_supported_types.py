"""Recount strict and pre-adjudicated supported types on the open MySQL validation only."""

import json
from collections import Counter
from hashlib import sha256
from math import isclose

from report_mysql_study_type_candidates import (
    DATA, ORDINARY, OUT, PARENT, by_id, checked_validation, checksum, csv_rows, load_json,
    reference, require,
)


def _scores(records, refs, threshold):
    support = Counter()
    obfuscated = Counter(exact_type=0, supported_base_instead=0, other_attack_type=0, missed_attack=0)
    attacks = Counter(total=0, flagged=0, strict_correct=0, supported_correct=0)
    normal_correct = 0
    for event_id, row in records.items():
        target, prediction = row["target"], row["prediction"]
        allowed = {target}
        if event_id in refs:
            ref = refs[event_id]
            require(ref["role"] == "validation" and target == ref["target"], "Context reference differs")
            if target == "obfuscated":
                require(ref["underlying_effect"] in ORDINARY, "Missing independent base effect")
                allowed.add(ref["underlying_effect"])
            require(set(ref["supported_tags"]) == allowed, "Unexpected reference tags")
        else:
            require(target in {"legit", "sqli"} and row["group"].startswith("svop_"),
                    "Unexpected public validation target or group")
        tags = json.loads(row["supported_tags"])
        require(isinstance(tags, list) and len(tags) == len(allowed) and set(tags) == allowed,
                "Prediction archive differs from the supported reference")
        flagged = float(row["gate_score"]) >= threshold
        require(row["gate_prediction"] == str(int(flagged))
                and prediction == (row["type_if_flagged"] if flagged else "legit"),
                "Final output is inconsistent with the frozen threshold")
        support[target] += 1
        if target == "legit":
            normal_correct += prediction == target
            continue
        attacks["total"] += 1
        attacks["flagged"] += flagged
        attacks["strict_correct"] += prediction == target
        attacks["supported_correct"] += prediction in allowed
        if target == "obfuscated":
            if not flagged:
                obfuscated["missed_attack"] += 1
            elif prediction == target:
                obfuscated["exact_type"] += 1
            elif prediction in allowed:
                obfuscated["supported_base_instead"] += 1
            else:
                obfuscated["other_attack_type"] += 1
    require(support == {"legit": 600, "sqli": 150, "privilege": 150, "exfiltration": 150, "obfuscated": 150}
            and sum(obfuscated.values()) == support["obfuscated"]
            and attacks["supported_correct"] - attacks["strict_correct"] == obfuscated["supported_base_instead"],
            "Open cohort or supported-type accounting differs")
    return {
        "all": {"total": len(records), "strict_correct": attacks["strict_correct"] + normal_correct,
                "supported_correct": attacks["supported_correct"] + normal_correct},
        "attacks": dict(attacks),
        "legit": {"total": support["legit"], "false_alarms": support["legit"] - normal_correct},
        "obfuscated": {"total": support["obfuscated"], **obfuscated},
    }


def open_scores():
    plan = load_json(OUT / "protocol.json")
    nominations = load_json(OUT / "oof.json")
    evaluation = load_json(OUT / "validation.json")
    require(evaluation["protocol_sha256"] == nominations["protocol_sha256"] == checksum(OUT / "protocol.json")
            and evaluation["oof_sha256"] == checksum(OUT / "oof.json")
            and evaluation["selected"] == nominations["selected"]
            and evaluation["protocol"]["model_freeze_sha256"] == plan["freeze_sha256"] == checksum(PARENT / "freeze.json"),
            "Open evaluation differs from the frozen protocol or nominations")
    # Checks per-ID gates, scores, group, strict and supported tags against the
    # parent open release; also checks conditional/final routing and class matrices.
    checked_validation(plan, nominations, evaluation)
    release = load_json(DATA / "validation/release.json")
    require(release["roles"] == ["validation"] and
            checksum(DATA / "validation/manifest.json") == release["artifacts"]["manifest.json"],
            "Incorrect version of the open reference manifest")
    refs = reference("validation")
    rows = csv_rows(OUT / "validation_predictions.csv.gz", evaluation["predictions_sha256"])
    configs = load_json(PARENT / "freeze.json")["protocol"]["configuration"]
    require(set(evaluation["selected"]) == {"LogisticRegression", "LinearSVC", "RandomForest"},
            "Incomplete set of selected models")
    methods = {}
    for method, pick in evaluation["selected"].items():
        arm = pick["arm"]
        records = by_id([row for row in rows if row["method"] == f"{method}/{arm}"])
        digest = sha256(json.dumps(sorted(records), separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()
        require(digest == evaluation["validation_ids_sha256"] and refs.keys() <= records.keys(),
                "Open validation IDs differ")
        scores = _scores(records, refs, configs[method]["threshold"])
        saved = evaluation["models"][method][arm]["overall"]
        require(isclose(scores["all"]["supported_correct"] / len(records), saved["acceptable_accuracy"])
                and isclose(scores["all"]["strict_correct"] / len(records), saved["accuracy"]),
                "Totals differ from published accuracies")
        methods[method] = {"arm": arm, **scores}
    return {"role": "open_validation", "prediction_sha256": evaluation["predictions_sha256"], "models": methods}


if __name__ == "__main__":
    print(json.dumps(open_scores(), ensure_ascii=False, indent=2))
