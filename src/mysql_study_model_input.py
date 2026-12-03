"""Fold-local encoding for the paired MySQL study, shared by LR, SVC and RF."""
from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix, hstack

from mysql_reference_features import REFERENCE_FEATURE_NAMES
from mysql_study_training_features import BASE_FEATURE_NAMES, JOURNAL_FEATURE_NAMES, study_contract_key, study_features
from train_mysql_grouped import encode
from train_mysql_policy_repair import portable_record


def _raw(row):
    return row.get("input", row)


@dataclass(frozen=True)
class StudyEncoder:
    sql_view: str
    with_text: bool
    fitted: dict


def fit_study_encoder(training_rows, *, sql_view="sql_template_parameters", with_text=True):
    """Fit the shared vocabulary and scaling on one stage's training rows only."""
    records = [portable_record({"input": _raw(row)}, sql_view) for row in training_rows]
    if not records:
        raise ValueError("A nonempty training partition is required to fit the encoder")
    fitted, _ = encode(records, "full_context", with_text)
    return StudyEncoder(sql_view, with_text, fitted)


@dataclass(frozen=True)
class StudyMatrices:
    without_journal: csr_matrix
    with_journal: csr_matrix
    reference_features: csr_matrix


def study_matrices(rows, contracts, encoder):
    """Transform unlabeled inputs with a fitted stage encoder and a trusted operation catalog."""
    records, reference = [], []
    for row in rows:
        raw = _raw(row)
        contract = contracts.get(study_contract_key(raw))
        observed = study_features(raw, contract)
        reference.append([observed[column] for column in REFERENCE_FEATURE_NAMES])
        records.append(portable_record({"input": raw}, encoder.sql_view))
    if records:
        _, prefix = encode(records, "full_context", encoder.with_text, encoder.fitted)
    else:
        width = len(encoder.fitted["vector"].vocabulary_)
        if encoder.with_text:
            width += len(encoder.fitted["tfidf"].vocabulary_)
        prefix = csr_matrix((0, width))
    shape = (len(records), len(REFERENCE_FEATURE_NAMES))
    facts = csr_matrix(np.asarray(reference, dtype=np.float64).reshape(shape))
    common = hstack([prefix, facts[:, :len(BASE_FEATURE_NAMES)]], format="csr")
    extended = hstack([common, facts[:, -len(JOURNAL_FEATURE_NAMES):]], format="csr")
    return StudyMatrices(common, extended, facts)
