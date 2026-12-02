"""Prepare the gate and attack-type inputs for the reference-journal experiment."""
from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix, hstack

from mysql_reference_features import REFERENCE_FEATURE_NAMES, reference_features
from train_mysql_grouped import encode
from train_mysql_policy_repair import infer_repaired, portable_record


VERSION = "mysql-reference-model-input-v1"


@dataclass(frozen=True)
class ReferenceModelInput:
    """Candidate joint estimator inputs. The last columns of both matrices are named
    by feature_names. These wider matrices require separately trained estimators.
    """

    gate: csr_matrix
    typer: csr_matrix
    reference: csr_matrix
    feature_names: tuple = REFERENCE_FEATURE_NAMES


def _with_reference(joint, encoder, records, reference):
    if records:
        _, prefix = encode(records, joint["view"], joint["tfidf"], fitted=encoder)
    else:
        width = len(encoder["vector"].vocabulary_)
        if joint["tfidf"]:
            width += len(encoder["tfidf"].vocabulary_)
        prefix = csr_matrix((0, width))
    return hstack((prefix, reference), format="csr")


def prepare_model_input(bundle, rows, contracts, registries):
    """Transform raw or prepared observations without learning columns from the batch.

    Supply the trusted operation contracts and matching registry snapshots externally,
    keyed by operation. Identifiers are used for that lookup only. The existing joint
    gate and type encoders have separate fitted vocabularies. Both receive the fixed
    journal suffix even if the historical vocabulary contains none of those fields.
    Raw observations are the source of all features, including on prepared wrappers.
    """
    joint = bundle["joint"]
    records, journal_rows = [], []
    for row in rows:
        raw = row.get("input", row)
        operation = raw.get("operation")
        contract = contracts.get(operation) if isinstance(operation, str) else None
        registry = registries.get(operation) if isinstance(operation, str) else None
        facts = reference_features(raw, contract, registry)
        journal_rows.append([facts[name] for name in REFERENCE_FEATURE_NAMES])
        records.append(portable_record({"input": raw}, joint["base_view"]))
    width = len(REFERENCE_FEATURE_NAMES)
    reference = csr_matrix(np.asarray(journal_rows, dtype=np.float64).reshape(len(records), width))
    return ReferenceModelInput(
        gate=_with_reference(joint, joint["gate_encoder"], records, reference),
        typer=_with_reference(joint, joint["type_encoder"], records, reference),
        reference=reference,
    )


def infer_legacy(bundle, rows):
    """Keep the original SQL/policy fallback and scores for historical rows.

    An absent or null journal identifies the historical format. Even a partially
    supplied journal belongs to the new input path, which represents unknowns.
    """
    inputs = [row.get("input", row) for row in rows]
    if any(raw.get("reference_evidence") is not None for raw in inputs):
        raise ValueError("A journal was supplied. Use prepare_model_input for the reference experiment.")
    return infer_repaired(bundle, inputs)
