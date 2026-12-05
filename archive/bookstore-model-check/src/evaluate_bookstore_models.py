"""Frozen binary SQLi attempt-origin evaluation on the open Bookstore cohort."""
import csv
import json
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score

from audit_mysql_external_pilot import APP, DETECTOR_TEMPLATE, OP, OUT as PILOT, PRIVATE, digest, write_csv
from ml_models import binary_scores
from mysql_contract_v2 import TemplateContract
from mysql_parameter_views import parameter_evidence, probe_evidence
from storage import ROOT as PROJECT_ROOT


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/bookstore_model_check"
MANIFEST = PILOT / "bookstore_members.csv"
FROZEN_MEMBERS_SHA256_LF = "c277be3f533e873b2c6033e988c76478d5c8146968c8bae88352423701821307"
# Previously recorded in mysql_text_context/freeze_before_400.json and
# mysql_random_forest_cycle/selection.json (primary), prior to the Bookstore pilot.
MODELS = {
    "LogisticRegression": ("mysql_text_context/LogisticRegression_both.joblib",
                           "85b243c4953073ee4a690b659a0299d37e8822ed21eacc73a930e47784874b28"),
    "LinearSVC": ("mysql_text_context/LinearSVC_both.joblib",
                  "2fc864ae48d43c21e326186e31dc5e608303af9af5bb118cadac0ddc155fd8af"),
    "RandomForest": ("mysql_random_forest_cycle/RandomForest_both_leaf1.joblib",
                     "f6560ef35c7e0ddb156def9a8a7cee8b50be1e0ff150e0db94e8a74a58ce2fdf"),
}


def load_cohort():
    if digest(MANIFEST.read_bytes().replace(b"\r\n", b"\n")) != FROZEN_MEMBERS_SHA256_LF:
        raise ValueError("The original Bookstore pilot or its matched slice has changed")
    with MANIFEST.open(encoding="utf-8", newline="") as stream:
        members = list(csv.DictReader(stream))
    events = [json.loads(line) for line in PRIVATE.read_bytes().splitlines()]
    by_id = {event["id"]: event for event in events}
    if (len(events) != len(by_id) or len(members) != len(events)
            or {m["event_id"] for m in members} != by_id.keys()):
        raise ValueError("The local event IDs differ from the pilot manifest")
    records, inputs = [], []
    contract = TemplateContract(DETECTOR_TEMPLATE, {"title": "text"})
    for m in members:
        event = by_id[m["event_id"]]
        x, ref = event["input"], event["reference"]
        value = x["parameters"]["title"]
        verified = (x["application"] == APP and x["operation"] == OP and x["template"] == DETECTOR_TEMPLATE
                    and x["parameter_types"] == {"title": "text"} and set(x["parameters"]) == {"title"}
                    and x["dialect"] == "mysql" and m["role"] == "open_development_pilot"
                    and ref["source_id"] == m["source_id"] and ref["label"] == m["source_label"]
                    and digest(value) == m["value_sha256"] and digest(x["sql"]) == m["rendered_sql_sha256"])
        comparison = contract.compare(x["sql"])
        if not (verified and comparison["available"] and comparison["shape_matches"]
                and len(comparison["recovered_values"]) == 1):
            raise ValueError(f"Input or operation mismatch for {m['event_id']}")
        inputs.append(dict(sql=x["sql"], template_SQL=x["template"], parameters=x["parameters"],
                           contract=comparison))
        records.append(dict(event_id=m["event_id"], source_id=m["source_id"], reference=m["source_label"],
                            in_matched=int(m["in_punctuation_matched_slice"]),
                            punctuation=int(m["punctuation_in_value"]),
                            known_parameter_signal=int(bool(parameter_evidence(value) or probe_evidence(value)))))
    return records, inputs


def measures(group, method, expected, predicted, scores):
    tn, fp, fn, tp = map(int, confusion_matrix(expected, predicted, labels=[0, 1]).ravel())
    return dict(cohort=group, method=method, rows=len(expected), TP=tp, FP=fp, TN=tn, FN=fn,
                recall=tp / (tp + fn), FPR=fp / (fp + tn),
                F1=float(f1_score(expected, predicted, zero_division=0)),
                ROC_AUC=float(roc_auc_score(expected, scores)),
                max_sqli_score=float(scores[expected == 1].max()),
                max_legit_score=float(scores[expected == 0].max()))


def main():
    records, inputs = load_cohort()
    y = np.array([{"sqli": 1, "legit": 0}[r["reference"]] for r in records])
    matched = np.array([bool(r["in_matched"]) for r in records])
    punctuation = np.array([r["punctuation"] for r in records])
    if (Counter(y) != {0: 21, 1: 21} or Counter(y[matched]) != {0: 8, 1: 8}
            or not np.all(punctuation[matched])):
        raise ValueError("Pilot membership changed")
    groups = {"all_42": np.ones(len(y), dtype=bool), "punctuation_16": matched}
    metrics = [measures(name, "punctuation_rule", y[mask], punctuation[mask], punctuation[mask])
               for name, mask in groups.items()]
    models = {}
    for name, (rel_path, expected_hash) in MODELS.items():
        path = PROJECT_ROOT / ".local" / rel_path
        if digest(path.read_bytes()) != expected_hash:
            raise ValueError(f"Frozen weights mismatch for {name}")
        model = joblib.load(path)
        matrix = model["encoder"].transform(inputs)
        scores = binary_scores(model["classifier"], matrix)
        threshold = float(model["threshold"])
        pred = (scores >= threshold).astype(int)
        for record, decision, score in zip(records, pred, scores, strict=True):
            record[name] = int(decision)
            record[name + "_score"] = float(score)
        for group, mask in groups.items():
            metrics.append(measures(group, name, y[mask], pred[mask], scores[mask]))
        models[name] = dict(artifact=rel_path, sha256=expected_hash, threshold=threshold,
                            score_type="decision_function" if hasattr(model["classifier"], "decision_function")
                            else "predict_proba")
    for record in records:
        votes = sum(record[name] for name in MODELS)
        record["disagreement"] = int(0 < votes < len(MODELS))
        misses = [name for name in MODELS if record[name] != int(record["reference"] == "sqli")]
        record["incorrect_models"] = "|".join(misses)
    summary = dict(task="binary SQLi attempt-origin", role="open_development_pilot",
                   manifest_sha256_lf=FROZEN_MEMBERS_SHA256_LF,
                   source_events_sha256=digest(PRIVATE.read_bytes()), models=models,
                   rows_scored=len(records), scope="one operation, one bound text parameter",
                   score_rule="score >= frozen threshold", fits=0, api_calls=0,
                   disagreements=sum(r["disagreement"] for r in records),
                   all_three_missed_sqli=sum(r["reference"] == "sqli" and not any(r[n] for n in MODELS)
                                              for r in records),
                   all_three_false_alarm=sum(r["reference"] == "legit" and all(r[n] for n in MODELS)
                                             for r in records))
    OUT.mkdir(parents=True, exist_ok=True)
    write_csv(OUT / "predictions.csv", records)
    write_csv(OUT / "metrics.csv", metrics)
    (OUT / "run.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(dict(metrics=metrics, disagreements=summary["disagreements"]), indent=2))


if __name__ == "__main__":
    main()
