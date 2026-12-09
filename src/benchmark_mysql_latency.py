"""Time the frozen local detectors on individual validation SQL strings."""
import argparse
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
from mysql_ml_data import BALANCED_RELEASE, BUNDLE_SHA256, _aligned_partition, _check_release
from mysql_ml_pipeline import MODELS, predict_sql
from mysql_ml_tuning import atomic_write
from prepare_mysql_llm_validation import OUTPUT as SUBSET_DIR, PARENT_HASH, SIZE, fingerprint
from rule_detectors import classify
from storage import ROOT, Storage, file_hash
from superviz_observed_parameters import masked_text
from train_mysql_ml import RESULT as ML_DIR


PASSES = 3
SEED = 42
OUTPUT = ROOT / "results/mysql_inference_time_v3.json"
SUBSET_OUTPUT = ROOT / "results/mysql_llm_v3_kimi500/local_timing.json"
LOCAL_BUNDLE = ROOT / ".local/superviz26_balanced/bundle.jsonl"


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


def database_samples(store, parent_ids):
    with store.connect() as conn:
        _check_release(conn)
        validation = _aligned_partition(conn, "validation")
    samples = [(label["sql_sha256"], row["sql_text"])
               for label, row in zip(validation.labels, validation.inputs, strict=True)]
    ids = {key for key, _ in samples}
    if len(ids) != len(samples) or ids != parent_ids:
        raise ValueError("Database rows and published prediction IDs differ")
    return samples


def frozen_subset_samples(parent_ids):
    cohort = json.loads((SUBSET_DIR / "validation_500.json").read_text(encoding="utf-8"))
    selected = cohort["sql_sha256"]
    selected_ids = set(selected)
    if (cohort["release"] != BALANCED_RELEASE or cohort["split"] != "validation"
            or fingerprint(parent_ids) != PARENT_HASH or cohort["parent_sql_sha256"] != PARENT_HASH
            or len(selected) != SIZE or len(selected_ids) != SIZE or cohort["rows"] != SIZE
            or fingerprint(selected) != cohort["subset_sql_sha256"] or not selected_ids <= parent_ids):
        raise ValueError("The frozen validation subset or parent population differs")
    if file_hash(LOCAL_BUNDLE) != BUNDLE_SHA256:
        raise ValueError("Local SQL bundle differs from the frozen release")
    sql_by_id = {}
    with LOCAL_BUNDLE.open("rb") as stream:
        for line in stream:
            if b'"split":"validation"' not in line:
                continue
            row = json.loads(line)
            key = row["sql_sha256"]
            if key in selected_ids:
                if row["split"] != "validation" or sha256(row["sql_text"].encode()).hexdigest() != key:
                    raise ValueError("Subset SQL or split differs from the frozen validation")
                sql_by_id[key] = row["sql_text"]
    if sql_by_id.keys() != selected_ids:
        raise ValueError("Frozen validation SQL missing from the local bundle")
    return [(key, sql_by_id[key]) for key in selected]


def main(*, validation_500=False):
    store = Storage()
    _, regex_commit = committed_freeze(REGEX_DIR)
    ml = published(ML_DIR / "predictions.csv.gz", {name: name for name in MODELS})
    regex = published(REGEX_DIR / "predictions.csv.gz", {"regex": "prediction"})
    if regex.keys() != ml.keys():
        raise ValueError("Published validation prediction IDs differ")
    if validation_500:
        samples = frozen_subset_samples(ml.keys())
    else:
        samples = database_samples(store, ml.keys())
    ids = {key for key, _ in samples}
    expected = {key: ml[key] | regex[key] for key in ids}
    manifest = json.loads((ML_DIR / "models.json").read_text(encoding="utf-8"))
    detectors = {"regex": regex_label}
    artifacts = {}
    forest_workers = None
    for name in MODELS:
        artifacts[name] = manifest["models"][name]["artifact_id"]
        artifact_id = artifacts[name]
        if validation_500:
            path = store.artifact_path(f"objects/{artifact_id[:2]}/{artifact_id}.joblib")
            if file_hash(path) != artifact_id:
                raise ValueError(f"{name} differs from its frozen artifact hash")
        else:
            path = store.get_artifact(artifact_id)
        model = joblib.load(path)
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
        "population_sha256": fingerprint(ids),
        "measured_utc": datetime.now(timezone.utc).isoformat(), "passes": PASSES, "seed": SEED,
        "scope": "Single raw SQL to class including preprocessing, sequential calls, models resident in memory.",
        "warmup": "5 calls on a separate SQL per method and pass, then empty SQL masking cache.",
        "exclusions": ["SQL execution", "model load", "database read", "prediction checks", "LLM calls"],
        "python": platform.python_version(), "os": platform.platform(), "cpu": platform.processor(),
        "native_threads": 1, "random_forest_n_jobs": forest_workers,
        "ml_artifacts": artifacts, "regex_freeze_commit": regex_commit,
        "methods": {name: {**stats(values), "by_pass": by_pass[name]} for name, values in times.items()},
    }
    output = OUTPUT
    if validation_500:
        output = SUBSET_OUTPUT
        output.parent.mkdir(parents=True, exist_ok=True)
        report["cohort_manifest"] = "results/mysql_llm_v3/validation_500.json"
        report["parent_sql_sha256"] = PARENT_HASH
        report["bundle_sha256"] = BUNDLE_SHA256
    atomic_write(output, (json.dumps(report, indent=2, allow_nan=False) + "\n").encode())
    print(output.name, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validation-500", action="store_true", help="Time the frozen LLM validation cohort")
    main(validation_500=parser.parse_args().validation_500)
