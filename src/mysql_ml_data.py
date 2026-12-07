"""Read the pinned SQL-only ML development data and verify the training folds."""
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
import json

from sklearn.model_selection import StratifiedGroupKFold

from mysql_release_features import FEATURE_VERSION, extract_features
from mysql_sql_release_v2 import BALANCED_RELEASE, CLASSES, canonical, read_model_inputs
from storage import Storage
from superviz_observed_parameters import masked_text


BUNDLE_SHA256 = "1ba61979e49202edb886bee2f5cd1c08874148f43bca30cd8c8679dfd8f055d5"
DEVELOPMENT_ROWS = {"train": 11198, "validation": 1592}
TARGET_CLASSES = frozenset(CLASSES) | {"obfuscated"}
TARGET_VERSION = "five-class-obfuscation-first-v1"


@dataclass
class Partition:
    split: str
    inputs: list
    labels: list
    excluded_ambiguous: int = 0


def _aligned_partition(conn, split):
    if split not in DEVELOPMENT_ROWS:
        raise ValueError("ML preparation accepts only train and validation")
    return _read_partition(conn, split, DEVELOPMENT_ROWS[split])


def _read_partition(conn, split, expected_rows):
    membership = conn.execute("""
        SELECT sql_sha256, target_class, target_basis, group_id
        FROM nirs.mysql_sql_v3_targets WHERE release_id = %s AND split = %s
    """, (BALANCED_RELEASE, split))
    labels_by_hash = {row["sql_sha256"]: row for row in membership}
    schema = {key for key in extract_features("SELECT 1") if not key.startswith("qa_")}
    inputs, labels = [], []
    ambiguous = 0
    for row in read_model_inputs(conn, split):
        key = row["sql_sha256"]
        if sha256(row["sql_text"].encode("utf-8")).hexdigest() != key:
            raise ValueError("SQL fingerprint differs from its stored hash")
        if set(row["features"]) != schema:
            raise ValueError("input differs from the release feature schema")
        label = labels_by_hash.pop(key, None)
        if label is None:
            raise ValueError("duplicate input or missing label")
        if label["target_basis"] == "obfuscation_ambiguous" and label["target_class"] is None:
            ambiguous += 1
            continue
        if label["target_class"] not in TARGET_CLASSES:
            raise ValueError("unexpected five-class target")
        inputs.append({"sql_text": row["sql_text"], "features": row["features"]})
        labels.append(label)
    if labels_by_hash or len(inputs) + ambiguous != expected_rows:
        raise ValueError(f"incomplete {split} partition")
    return Partition(split, inputs, labels, ambiguous)


def _check_release(conn):
    conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
    active = conn.execute("""
        SELECT release_id, bundle_sha256, feature_version
        FROM nirs.mysql_sql_v2_active JOIN nirs.mysql_sql_v2_releases USING (release_id)
        WHERE singleton
    """).fetchone()
    if active != {"release_id": BALANCED_RELEASE, "bundle_sha256": BUNDLE_SHA256,
                  "feature_version": FEATURE_VERSION}:
        raise ValueError("active database release differs from the pinned ML release")


def load_development(store):
    with store.connect() as conn:
        _check_release(conn)
        train = _aligned_partition(conn, "train")
        validation = _aligned_partition(conn, "validation")
    for key in ("group_id", "sql_sha256"):
        if {r[key] for r in train.labels}.intersection(r[key] for r in validation.labels):
            raise ValueError(f"{key} overlaps training and validation")
    return train, validation


def load_open_diagnostic(store, train, validation):
    """Read the fixed open diagnostic partition for evaluation of frozen models."""
    with store.connect() as conn:
        _check_release(conn)
        diagnostic = _read_partition(conn, "diagnostic", 3210)
    for key in ("group_id", "sql_sha256"):
        known = {row[key] for partition in (train, validation) for row in partition.labels}
        if any(row[key] in known for row in diagnostic.labels):
            raise ValueError(f"{key} overlaps development and open diagnostics")
    return diagnostic


def training_folds(partition):
    if partition.split != "train":
        raise ValueError("folds can only be built from train")
    labels = partition.labels
    groups = [row["group_id"] for row in labels]
    strata = [row["target_class"] for row in labels]
    folds = list(StratifiedGroupKFold(3, shuffle=False).split(groups, strata, groups))
    for fit, held in folds:
        if {groups[i] for i in fit}.intersection(groups[i] for i in held):
            raise ValueError("group crosses fold boundary")
        for indices in (fit, held):
            if {strata[i] for i in indices} != TARGET_CLASSES:
                raise ValueError("fold lacks required target classes")
    return folds


def counts(labels):
    return {"rows": len(labels), "groups": len({row["group_id"] for row in labels}),
            "classes": dict(Counter(row["target_class"] for row in labels)),
            "target_basis": dict(Counter(row["target_basis"] for row in labels))}


def representation_collisions(train):
    """Count conflicting training labels among inputs equal before vectorization."""
    if train.split != "train":
        raise ValueError("representation checks can only use train")
    tables = {view: defaultdict(Counter) for view in ("structure", "structure_and_masked_text")}
    for row, labels in zip(train.inputs, train.labels, strict=True):
        structure = canonical(row["features"])
        views = {"structure": structure, "structure_and_masked_text": (structure, masked_text(row["sql_text"]))}
        for view, key in views.items():
            tables[view][key][labels["target_class"]] += 1
    result = {}
    for view, table in tables.items():
        mixed = [votes for votes in table.values() if len(votes) > 1]
        by_label_set = Counter()
        for votes in mixed:
            by_label_set[" / ".join(sorted(votes))] += votes.total()
        result[view] = {
            "labeled_rows": sum(votes.total() for votes in table.values()), "mixed_signatures": len(mixed),
            "rows_in_mixed_signatures": sum(by_label_set.values()), "mixed_rows_by_label_set": dict(by_label_set),
            "minimum_errors": sum(votes.total() - max(votes.values()) for votes in mixed),
        }
    return result


if __name__ == "__main__":
    train, validation = load_development(Storage())
    print(json.dumps({"release": BALANCED_RELEASE, "bundle_sha256": BUNDLE_SHA256, "target_version": TARGET_VERSION,
                      "train": {**counts(train.labels), "excluded_ambiguous": train.excluded_ambiguous},
                      "validation": {**counts(validation.labels), "excluded_ambiguous": validation.excluded_ambiguous},
                      "train_collisions": representation_collisions(train),
                      "held_out_train_folds": [counts([train.labels[i] for i in held])
                                               for _, held in training_folds(train)]},
                     sort_keys=True, indent=2))
