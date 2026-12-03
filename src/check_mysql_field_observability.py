"""Replay one matched laboratory operation from frozen training archives, without fitting models."""
import json

from check_mysql_study_journal_parity import replay_snapshots
from mysql_corpus_design import read_gz
from mysql_reference_features import REFERENCE_FEATURE_NAMES
from mysql_study_training_features import JOURNAL_FEATURE_NAMES, study_contract_key, study_features, training_contracts
from prepare_mysql_study_training import require, without_correlation
from run_mysql_study_type_candidates import read_prediction_archive
from storage import ROOT, file_hash
from train_mysql_reference_study import id_digest


OPERATION = ("field_laboratory", "field_laboratory_requested_role_assignment", 1)
IDS = {
    "obfuscated": "mst_a98fae4bf29c134dfb3bc090",
    "privilege": "mst_b222e96707fe475ca9af9e0e",
    "legit": "mst_ae4dd5338085584f09f4db95",
}
PILOT = ROOT / "data/scenarios/mysql_policy_coverage_pilot_v1"
TRAIN = ROOT / "data/scenarios/mysql_reference_study_v1/train"
OOF = ROOT / "results/mysql_study_type_candidates"


def _read_events(folder, checksums, name):
    path = folder / name
    require(file_hash(path) == checksums[name], f"Different archive: {path}")
    rows = [r for r in read_gz(path) if r["id"] in IDS.values()]
    require(len(rows) == len(IDS) and {r["id"] for r in rows} == set(IDS.values()),
            f"Missing or duplicated study events: {path}")
    return {r["id"]: r for r in rows}


def _heldout_predictions(group):
    report = json.loads((OOF / "oof.json").read_bytes())
    votes = read_prediction_archive(OOF / "oof_predictions.csv.gz", report["predictions_sha256"])
    held = [row for row in votes if row["group"] == group]
    require(id_digest(held) == report["folds"][group]["held_ids_sha256"], "OOF group membership differs")
    methods = {name: selection["arm"] for name, selection in report["selected"].items()}
    require(set(methods) == {"LogisticRegression", "LinearSVC", "RandomForest"}, "Unexpected set of typers")
    matches = {row["id"]: row for row in held if row["id"] in IDS.values()}
    require(set(matches) == {IDS["obfuscated"], IDS["privilege"]}, "Attack-only OOF membership differs")
    result = {}
    for label in ("obfuscated", "privilege"):
        row = matches[IDS[label]]
        require(row["target"] == label, "OOF reference label differs from the original training row")
        result[row["id"]] = {name: row[f"{name}/{arm}"] for name, arm in methods.items()}
    return result


def historical_check():
    """Return original train observations, fit-free facts and existing conditional OOF votes in compact form."""
    manifest = json.loads((PILOT / "manifest.json").read_bytes())
    parent = json.loads((TRAIN / "release.json").read_bytes())
    train_manifest = json.loads((TRAIN / "manifest.json").read_bytes())
    require(manifest["roles"] == parent["roles"] == ["train"] and train_manifest["role"] == "train"
            and manifest["parent_release"] == parent["release"]
            and manifest["parent_row_sha256"] == parent["row_sha256"], "Training release lineage differs")
    original = _read_events(PILOT, manifest["archives"], "observations.jsonl.gz")
    references = _read_events(PILOT, manifest["archives"], "references.jsonl.gz")
    parent_inputs = _read_events(TRAIN, train_manifest["sha256"], "observations.jsonl.gz")
    parent_refs = _read_events(TRAIN, train_manifest["sha256"], "references.jsonl.gz")
    groups = {r["group"] for r in references.values()}
    require(len(groups) == 1, "The three events must belong to one held group")
    group = groups.pop()
    predictions = _heldout_predictions(group)
    contract = training_contracts()[OPERATION]
    field = contract["fact_field"]
    rows = []
    feature_rows = {}
    for label, rid in IDS.items():
        raw = original[rid]["input"]
        row = references[rid]
        ref = row["study_reference"]
        require(row["encoding"] == "original" and row["parent_id"] == ref["id"] == rid
                and ref["role"] == "train" and "ctx/" + ref["group"] == group
                and ref == parent_refs[rid] and original[rid] == parent_inputs[rid], "Original event lineage differs")
        require(study_contract_key(raw) == OPERATION and ref["target"] == row["target"] == label
                and ref["cause"] == ("controlled" if label == "obfuscated" else "technical_fault"),
                "Unexpected laboratory operation or reference")
        facts = study_features(raw, contract)
        coverage, bits = replay_snapshots(raw, field)
        require(set(facts) == set(REFERENCE_FEATURE_NAMES) and facts == row["study_features"]
                and tuple(facts[name] for name in JOURNAL_FEATURE_NAMES) == bits,
                "Independent snapshot replay and registered facts disagree")
        require(coverage == ref["availability"] == "full" and ref["stage"] == "after_review"
                and ref["change"] == "omitted" and facts["reference.after_review"] and facts["reference.field_omitted"],
                "The compared observations do not share the field omission after review")
        feature_rows[label] = facts
        rows.append(dict(id=rid, target=label, reference_cause=ref["cause"], features=facts,
                         oof_type_prediction=predictions.get(rid)))

    def differences(left, right):
        return [key for key in REFERENCE_FEATURE_NAMES if feature_rows[left][key] != feature_rows[right][key]]

    attacks_equal = (without_correlation(original[IDS["obfuscated"]]["input"])
                     == without_correlation(original[IDS["privilege"]]["input"]))
    return dict(release=parent["release"], application=OPERATION[0], operation=OPERATION[1], field=field,
                group=group, rows=rows, attack_feature_differences=differences("obfuscated", "privilege"),
                legit_feature_differences=differences("obfuscated", "legit"),
                attack_raw_inputs_equal_without_event_id=attacks_equal)


if __name__ == "__main__":
    print(json.dumps(historical_check(), ensure_ascii=False, indent=2))
