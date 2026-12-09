"""Freeze a representative subset of the existing v3 validation and rescore local methods."""
from collections import Counter, defaultdict
import csv
import gzip
from hashlib import sha256
import json

from mysql_ml_data import BALANCED_RELEASE, _aligned_partition, _check_release
from mysql_ml_evaluation import CLASSES, class_metrics
from mysql_ml_pipeline import MODELS
from mysql_ml_tuning import atomic_write
from storage import ROOT, Storage


OUTPUT = ROOT / "results/mysql_llm_v3"
PARENT_HASH = "2bb75a5b711ff16b6a2ddb7ec6ab3b802fa542f8836bc065ed466ffc4d7e6445"
SIZE = 500
SEED = "mysql-sql-only-v3/llm/500/v1"


def fingerprint(ids):
    return sha256("\n".join(sorted(ids)).encode()).hexdigest()


def order(domain, value):
    return sha256(f"{SEED}/{domain}/{value}".encode()).hexdigest()


def select(labels):
    """Proportional class quotas, then sample systematically across source and group."""
    counts = Counter(row["target_class"] for row in labels)
    if set(counts) != set(CLASSES):
        raise ValueError("Missing or unexpected class")
    total = len(labels)
    quotas = {c: SIZE * counts[c] // total for c in CLASSES}
    by_remainder = sorted(CLASSES, key=lambda c: -(SIZE * counts[c] % total))
    for c in by_remainder[:SIZE - sum(quotas.values())]:
        quotas[c] += 1
    strata = defaultdict(list)
    for row in labels:
        strata[row["target_class"]].append(row)
    selected = []
    for c in CLASSES:
        rows = sorted(strata[c], key=lambda r: (r["group_id"].split("/")[0],
                      order("group", r["group_id"]), order("row", r["sql_sha256"])))
        # A seeded starting offset and equidistant positions give each contiguous
        # group its proportional share, to within one item in this class.
        n, k = len(rows), quotas[c]
        offset = int(order("offset", c), 16) % n
        selected.extend(rows[(offset + i * n) // k] for i in range(k))
    return sorted(selected, key=lambda r: order("evaluation-order", r["sql_sha256"]))


def saved_predictions(path, columns, parent):
    predictions = {}
    with gzip.open(path, "rt", encoding="utf-8", newline="") as stream:
        for r in csv.DictReader(stream):
            if r["split"] != "validation":
                continue
            key = r["sql_sha256"]
            if key not in parent or key in predictions:
                raise ValueError(f"Unexpected or duplicate validation SQL in {path}")
            if any(r[k] != str(parent[key][k]) for k in ("target_class", "target_basis", "group_id")):
                raise ValueError("Label or group disagrees with the v3 database")
            predictions[key] = {name: r[col] for name, col in columns.items()}
    if predictions.keys() != parent.keys():
        raise ValueError(f"Incomplete validation predictions in {path}")
    return predictions


def selection_manifest(labels):
    parent = {r["sql_sha256"]: r for r in labels}
    if len(parent) != 1591 or fingerprint(parent) != PARENT_HASH:
        raise ValueError("The source validation is different from the one evaluated by ML and Regex")
    selected = select(labels)
    ids = [r["sql_sha256"] for r in selected]
    if len(set(ids)) != SIZE or not set(ids) <= parent.keys():
        raise ValueError("Invalid subset")
    return {"release": BALANCED_RELEASE, "split": "validation", "parent_sql_sha256": PARENT_HASH,
                "subset_sql_sha256": fingerprint(ids), "seed": SEED, "rows": SIZE,
                "selection": "Proportional class quotas with largest remainders; systematic within class sorted by source, seeded group and SQL.",
                "classes": dict(Counter(r["target_class"] for r in selected)),
                "sources": dict(Counter(r["group_id"].split("/")[0] for r in selected)),
                "groups": len({r["group_id"] for r in selected}),
                "sqli_groups": len({r["group_id"] for r in selected if r["target_class"] == "sqli"}),
                "sql_sha256": ids}

def local_summary(manifest, parent):
    ids = manifest["sql_sha256"]
    metrics = {}
    truth = [parent[key]["target_class"] for key in ids]
    for folder, columns in (("mysql_ml_v3", {m: m for m in MODELS}), ("mysql_regex_v3", {"regex": "prediction"})):
        lookup = saved_predictions(ROOT / "results" / folder / "predictions.csv.gz", columns, parent)
        for method in columns:
            metrics[method] = class_metrics(truth, [lookup[key][method] for key in ids])
    return {"release": BALANCED_RELEASE, "subset_sql_sha256": manifest["subset_sql_sha256"], "methods": metrics}


def main():
    with Storage().connect() as con:
        _check_release(con)
        validation = _aligned_partition(con, "validation")
    manifest = selection_manifest(validation.labels)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    path = OUTPUT / "validation_500.json"
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != manifest:
            raise ValueError("Refusing to replace a different frozen validation subset")
    else:
        atomic_write(path, (json.dumps(manifest, indent=2) + "\n").encode())

    # Predictions are opened only after the subset has been frozen.
    parent = {r["sql_sha256"]: r for r in validation.labels}
    summary = local_summary(manifest, parent)
    atomic_write(OUTPUT / "local_methods_500.json", (json.dumps(summary, indent=2) + "\n").encode())
    print({k: v for k, v in manifest.items() if k != "sql_sha256"})
    print({m: round(values["macro_f1"], 5) for m, values in summary["methods"].items()})


if __name__ == "__main__":
    main()
