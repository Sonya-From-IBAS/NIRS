"""Time the frozen local detectors on individual validation SQL strings."""
import csv
import gzip
import json
import platform
import random
from datetime import datetime, timezone
from functools import partial
from hashlib import sha256
from statistics import mean, median
from time import perf_counter_ns

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from evaluate_mysql_regex import RESULT as REGEX_DIR, committed_freeze
from mysql_ml_data import BALANCED_RELEASE, _aligned_partition, _check_release
from mysql_ml_pipeline import MODELS, predict_sql
from mysql_ml_tuning import atomic_write
from rule_detectors import classify
from storage import ROOT, Storage
from superviz_observed_parameters import masked_text
from train_mysql_ml import RESULT as ML_DIR


PASSES = 3
SEED = 42
OUTPUT = ROOT / "results/mysql_inference_time_v3.json"


def published(path, fields):
    with gzip.open(path, "rt", encoding="utf-8", newline="") as stream:
        rows = [r for r in csv.DictReader(stream) if r["split"] == "validation"]
    result = {r["sql_sha256"]: {name: r[col] for name, col in fields.items()} for r in rows}
    if len(result) != len(rows):
        raise ValueError(f"Duplicate validation IDs in {path}")
    return result


def stats(ns):
    return {"calls": len(ns), "mean_ms": mean(ns) / 1e6, "median_ms": median(ns) / 1e6,
            "p95_ms": float(np.percentile(ns, 95)) / 1e6}


def regex_label(sql):
    return classify(sql).label


def main():
    store = Storage()
    _, regex_commit = committed_freeze(REGEX_DIR)
    with store.connect() as conn:
        _check_release(conn)
        validation = _aligned_partition(conn, "validation")
    samples = [(label["sql_sha256"], row["sql_text"])
               for label, row in zip(validation.labels, validation.inputs, strict=True)]
    ids = {key for key, _ in samples}
    ml = published(ML_DIR / "predictions.csv.gz", {name: name for name in MODELS})
    regex = published(REGEX_DIR / "predictions.csv.gz", {"regex": "prediction"})
    if len(ids) != len(samples) or ml.keys() != ids or regex.keys() != ids:
        raise ValueError("Database rows and published prediction IDs differ")
    expected = {key: ml[key] | regex[key] for key in ids}
    manifest = json.loads((ML_DIR / "models.json").read_text(encoding="utf-8"))
    detectors = {"regex": regex_label}
    artifacts = {}
    forest_workers = None
    for name in MODELS:
        artifacts[name] = manifest["models"][name]["artifact_id"]
        model = joblib.load(store.get_artifact(artifacts[name]))
        detectors[name] = partial(predict_sql, model)
        if name == "random_forest":
            forest_workers = model.named_steps["classifier"].n_jobs

    times = {name: [] for name in detectors}
    by_pass = {name: [] for name in detectors}
    names = list(detectors)
    with threadpool_limits(limits=1):
        for turn in range(PASSES):
            ordered = list(samples)
            random.Random(SEED + turn).shuffle(ordered)
            for name in names[turn:] + names[:turn]:
                predict = detectors[name]
                for _ in range(5):
                    predict("SELECT COUNT(*) FROM orders")
                masked_text.cache_clear()
                elapsed = []
                for key, sql in ordered:
                    start = perf_counter_ns()
                    label = predict(sql)
                    end = perf_counter_ns()
                    if label != expected[key][name]:
                        raise ValueError(f"{name} disagrees with published prediction for {key}")
                    elapsed.append(end - start)
                times[name].extend(elapsed)
                by_pass[name].append(stats(elapsed))
                print(f"Pass {turn + 1}/{PASSES}: {name} complete", flush=True)

    report = {
        "release": BALANCED_RELEASE, "split": "validation", "rows": len(samples),
        "population_sha256": sha256("\n".join(sorted(ids)).encode()).hexdigest(),
        "measured_utc": datetime.now(timezone.utc).isoformat(), "passes": PASSES, "seed": SEED,
        "scope": "Single raw SQL to class including preprocessing, sequential calls, models resident in memory.",
        "warmup": "5 calls on a separate SQL per method and pass, then empty SQL masking cache.",
        "exclusions": ["SQL execution", "model load", "database read", "prediction checks", "LLM calls"],
        "python": platform.python_version(), "os": platform.platform(), "cpu": platform.processor(),
        "native_threads": 1, "random_forest_n_jobs": forest_workers,
        "ml_artifacts": artifacts, "regex_freeze_commit": regex_commit,
        "methods": {name: {**stats(values), "by_pass": by_pass[name]} for name, values in times.items()},
    }
    atomic_write(OUTPUT, (json.dumps(report, indent=2, allow_nan=False) + "\n").encode())
    print(OUTPUT.name, flush=True)


if __name__ == "__main__":
    main()
