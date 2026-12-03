"""Replay frozen typers on known obfuscations and trace their scores to observed feature blocks."""
import json
from pathlib import Path

import joblib
import numpy as np

from mysql_study_model_input import study_matrices
from mysql_study_training_features import BASE_FEATURE_NAMES, JOURNAL_FEATURE_NAMES, training_contracts
from mysql_study_validation_features import validation_contracts, validation_matrices
from register_mysql_study_training import load_training
from register_mysql_study_validation import load_validation
from storage import Storage, digest
from train_mysql_grouped import as_json


ROOT = Path(__file__).resolve().parents[1]
FROZEN = ROOT / "results/mysql_reference_study_v1"
OUT = ROOT / "results/mysql_reference_transfer_audit/frozen_typers.json"


def column_blocks(encoder, width):
    features = encoder.fitted["vector"].get_feature_names_out()
    word_end = len(features) + len(encoder.fitted["tfidf"].vocabulary_)
    policy_end = word_end + len(BASE_FEATURE_NAMES)
    if policy_end + len(JOURNAL_FEATURE_NAMES) != width:
        raise ValueError("Frozen column layout differs from the study encoder")
    return {
        "sql_template_structure": [i for i, f in enumerate(features) if f.startswith(
            ("sql_structure.", "template_structure.", "structure_delta."))],
        "parameters": [i for i, f in enumerate(features) if f.startswith("parameters.")],
        "historical_policy": [i for i, f in enumerate(features) if f.startswith("context.")],
        "sql_template_tfidf": list(range(len(features), word_end)),
        "reference_policy": list(range(word_end, policy_end)),
        "journal": list(range(policy_end, width)),
    }


def replay(bundle, rows, catalog, transform):
    encoder, estimator = bundle["type_encoder"], bundle["typer"]
    matrix = transform([r["input"] for r in rows], catalog, encoder).with_journal
    blocks = column_blocks(encoder, matrix.shape[1])
    if sorted(i for cols in blocks.values() for i in cols) != list(range(matrix.shape[1])):
        raise ValueError("Feature blocks do not partition the frozen classifier input")
    predictions = estimator.predict(matrix)
    legacy = blocks["historical_policy"]
    def predict_without(columns):
        multiplier = np.ones(matrix.shape[1])
        multiplier[columns] = 0
        masked = matrix.multiply(multiplier).tocsr()
        masked.eliminate_zeros()
        return estimator.predict(masked)

    no_legacy = predict_without(legacy)
    resolved_column = encoder.fitted["vector"].vocabulary_["context.reference.resolved_record"]
    no_resolved = predict_without([resolved_column])
    report = dict(rows=len(rows), strict=int(sum(predictions == "obfuscated")),
                  nonzero_historical_policy=int(sum(matrix[:, legacy].getnnz(axis=1) > 0)),
                  nonzero_encoded_resolved_record=matrix[:, resolved_column].count_nonzero(),
                  raw_resolved_record=sum(any(isinstance(r["input"].get(field), dict) and r["input"][field]
                                              for field in ("resolved_card", "resolved_dossier")) for r in rows),
                  strict_with_only_resolved_record_zeroed=int(sum(no_resolved == "obfuscated")),
                  strict_with_historical_policy_zeroed=int(sum(no_legacy == "obfuscated")),
                  changed_with_historical_policy_zeroed=int(sum(no_legacy != predictions)))
    if not hasattr(estimator, "coef_"):
        return report

    # Compute the score for obfuscation minus the score for its known underlying
    # effect. The reference label is used for this post-hoc comparison only.
    classes = list(estimator.classes_)
    underlying = [set(row["supported_tags"]) - {"obfuscated"} for row in rows]
    if any(len(tags) != 1 or not tags <= {"exfiltration", "privilege"} for tags in underlying):
        raise ValueError("Expected one known base effect for each study obfuscation")
    index = np.array([classes.index(next(iter(tags))) for tags in underlying])
    obfuscated = classes.index("obfuscated")
    positions = np.arange(len(rows))
    components = {"intercept": estimator.intercept_[obfuscated] - estimator.intercept_[index]}
    for block, columns in blocks.items():
        scores = matrix[:, columns] @ estimator.coef_[:, columns].T
        components[block] = scores[:, obfuscated] - scores[positions, index]
    actual = estimator.decision_function(matrix)
    margin = actual[:, obfuscated] - actual[positions, index]
    if not np.allclose(sum(components.values()), margin, rtol=1e-10, atol=1e-10):
        raise ValueError("Linear contributions do not reproduce the frozen score")
    report["mean_score_obfuscated_minus_base"] = float(margin.mean())
    report["mean_score_contributions"] = {name: float(values.mean()) for name, values in components.items()}
    return report


def run():
    store = Storage()
    freeze = (FROZEN / "freeze.json").read_bytes()
    previous = json.loads((FROZEN / "validation.json").read_bytes())
    if digest(freeze) != previous["protocol"]["freeze"]:
        raise ValueError("Different models from the reported validation run")
    train = [r for r in load_training(store) if r["target"] == "obfuscated"]
    validation = [r for r in load_validation(store) if r["target"] == "obfuscated"]
    if (len(train), len(validation)) != (700, 150):
        raise ValueError("Unexpected obfuscation cohort")
    study = {}
    for method, arms in json.loads(freeze)["models"].items():
        bundle = joblib.load(store.get_artifact(arms["with_journal"]))
        if (bundle["method"], bundle["arm"]) != (method, "with_journal"):
            raise ValueError("Different model family or input")
        study[method] = dict(train=replay(bundle, train, training_contracts(), study_matrices),
                             validation=replay(bundle, validation, validation_contracts(), validation_matrices))
        prior = previous["models"][method]["with_journal"]["overall"]["per_class"]["obfuscated"]
        if study[method]["validation"]["strict"] != round(len(validation) * prior["type_recall_given_true_attack"]):
            raise ValueError("Different validation predictions from frozen type evaluation")
    return dict(model_freeze_sha256=digest(freeze), arm="with_journal", models=study)


if __name__ == "__main__":
    result = run()
    OUT.parent.mkdir(exist_ok=True, parents=True)
    OUT.write_bytes(as_json(result))
    print(OUT.name)
