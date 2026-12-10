"""Load the pinned development partitions and verify the published training folds."""
import csv
import gzip
from hashlib import sha256

from mysql_llm_validation_inputs import BUNDLE, _bundle_rows
from mysql_ml_data import DEVELOPMENT_ROWS, TARGET_CLASSES, Partition, training_folds
from mysql_ml_pipeline import sql_input
from storage import ROOT, file_hash


OOF = ROOT / "results/mysql_ml_v3/oof_predictions.csv.gz"
OOF_SHA256 = "3520b1a92d326e2052e934d1a75a0bfddc5c7b4348054d3ee3a4073326bd9280"
LABELED_ROWS = {"train": 11194, "validation": 1591}


def load_cascade_partition(split):
    """Return aligned SQL-only inputs and original five-class targets for one development split."""
    if split not in LABELED_ROWS:
        raise ValueError(f"Unknown cascade development split {split!r}")
    # _bundle_rows verifies the release SHA-256 and applies the deployed five-class target rules.
    members = sorted((row for row in _bundle_rows(BUNDLE) if row["split"] == split),
                     key=lambda row: row["sql_sha256"])
    sql_ids = {row["sql_sha256"] for row in members}
    if len(sql_ids) != len(members) or len(members) != DEVELOPMENT_ROWS[split]:
        raise ValueError(f"{split} has duplicate SQL fingerprints or an unexpected size")
    labeled = [row for row in members if row["target_class"] is not None]
    if len(labeled) != LABELED_ROWS[split] or {row["target_class"] for row in labeled} != TARGET_CLASSES:
        raise ValueError(f"{split} has an unexpected number or set of labels")
    if any(sha256(row["sql_text"].encode()).hexdigest() != row["sql_sha256"] for row in members):
        raise ValueError(f"A {split} SQL fingerprint differs from its stored hash")

    fields = ("sql_sha256", "target_class", "group_id", "target_basis", "source")
    labels = [{key: row[key] for key in fields} for row in labeled]
    partition = Partition(split, [], labels, len(members) - len(labeled))
    if split == "train":
        if file_hash(OOF) != OOF_SHA256:
            raise ValueError("Published OOF file differs from its frozen checksum")
        with gzip.open(OOF, "rt", encoding="utf-8", newline="") as stream:
            for label, saved in zip(labels, csv.DictReader(stream), strict=True):
                if any(label[key] != saved[key] for key in ("sql_sha256", "target_class", "group_id")):
                    raise ValueError("Training SQL, target, group or row order differs from the frozen OOF data")
                label["fold"] = int(saved["fold"])
        for fold_id, (_, held) in enumerate(training_folds(partition), start=1):
            if any(labels[i]["fold"] != fold_id for i in held):
                raise ValueError("Published OOF assignments differ from the original grouped training folds")
    partition.inputs = [sql_input(row["sql_text"]) for row in labeled]
    return partition


def load_cascade_training():
    """Return training inputs, five-class targets, groups and fold IDs in the published OOF order."""
    train = load_cascade_partition("train")
    return (train.inputs, [row["target_class"] for row in train.labels],
            [row["group_id"] for row in train.labels], [row["fold"] for row in train.labels])
