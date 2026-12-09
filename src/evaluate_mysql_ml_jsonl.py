"""Score a labelled JSONL with the three frozen MySQL classifiers."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import joblib

from mysql_ml_evaluation import CLASSES, class_metrics
from mysql_ml_pipeline import MODELS, sql_input
from storage import ROOT, Storage, file_hash


def evaluate(input_path):
    source = input_path.read_bytes()
    records, inputs, truth = [], [], []
    for line_no, line in enumerate(source.decode("utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        query = row["query"]
        original = row["label"]
        target = "sqli" if original == "sql injecttion" else original
        if target not in CLASSES or not isinstance(query, str) or not query.strip():
            raise ValueError(f"Invalid target or empty SQL on line {line_no}")
        inputs.append(sql_input(query))
        truth.append(target)
        records.append({
            "line": line_no, "sql_sha256": hashlib.sha256(query.encode()).hexdigest(),
            "source_label": original, "reference_label": target, "predictions": {},
        })
    if not records:
        raise ValueError("Empty evaluation file")

    manifest_path = ROOT / "results/mysql_ml_v3/models.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    store = Storage()
    metrics = {}
    for name in MODELS:
        artifact_id = manifest["models"][name]["artifact_id"]
        path = store.artifact_path(f"objects/{artifact_id[:2]}/{artifact_id}.joblib")
        if file_hash(path) != artifact_id:
            raise ValueError(f"Artifact checksum mismatch for {name}")
        predictions = joblib.load(path).predict(inputs).tolist()
        metrics[name] = class_metrics(truth, predictions)
        metrics[name]["artifact_sha256"] = artifact_id
        for record, label in zip(records, predictions, strict=True):
            record["predictions"][name] = label
    return {
        "input_file": input_path.name, "input_sha256": hashlib.sha256(source).hexdigest(),
        "release": manifest["release"], "target_version": manifest["target_version"],
        "class_counts": dict(Counter(truth)), "metrics": metrics, "records": records,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.input.resolve() == args.output.resolve():
        parser.error("Choose an output path distinct from the input JSONL")
    report = evaluate(args.input)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    for name, result in report["metrics"].items():
        print(f"{name}: {result['correct']}/{result['rows']}, macro-F1={result['macro_f1']:.4f}")
