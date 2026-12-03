"""Second-stage feature views for the MySQL transfer experiment."""
import numpy as np
from scipy.sparse import csr_matrix, hstack

from check_mysql_study_frozen_typers import column_blocks
from mysql_policy_features import policy_features
from mysql_reference_features import REFERENCE_FEATURE_NAMES
from train_mysql_policy_repair import comparable


OLD_OBJECT_FLAGS = {"context.reference.resolved_record", "context.reference.direct_business_field"}


def observation_flags(raw):
    """Return old rule coverage and presence of one observed lookup result, independently."""
    records = (raw.get("resolved_card"), raw.get("resolved_dossier"))
    object_observed = sum(isinstance(record, dict) and bool(record) for record in records) == 1
    legacy_rule_covered = comparable(policy_features(raw))
    return int(legacy_rule_covered), int(object_observed)


def summarize_coverage(rows):
    """Count all four observed coverage/object states per reference class for audit only."""
    counts = {}
    for row in rows:
        target = row["target"]
        if target not in counts:
            counts[target] = {f"rule_{rule}_object_{obj}": 0 for rule in (0, 1) for obj in (0, 1)}
        rule, obj = observation_flags(row["input"])
        counts[target][f"rule_{rule}_object_{obj}"] += 1
    return counts


def build_views(raw_rows, encoder, reference_matrix, full_matrix):
    """Use a fold-fitted encoder and the reference facts from the matching role adapter.

    The historical policy rules can be partly comparable even when their full
    coverage flag is zero. The ten reference facts separately contain the result
    and coverage of the application-specific trusted mandate check.
    """
    count = len(raw_rows)
    if reference_matrix.shape != (count, len(REFERENCE_FEATURE_NAMES)) or full_matrix.shape[0] != count:
        raise ValueError("Reference matrix, full matrix and observations differ in size")
    blocks = column_blocks(encoder, full_matrix.shape[1])
    facts = blocks["reference_policy"] + blocks["journal"]
    if (full_matrix[:, facts] != reference_matrix).nnz:
        raise ValueError("Reference facts differ from their registered column positions")
    if sorted(i for cols in blocks.values() for i in cols) != list(range(full_matrix.shape[1])):
        raise ValueError("Unrecognised input columns in study matrix")
    names = encoder.fitted["vector"].get_feature_names_out()
    remove = {i for i, name in enumerate(names) if name in OLD_OBJECT_FLAGS}
    keep = [i for i in range(full_matrix.shape[1]) if i not in remove]
    flags = csr_matrix(np.asarray([observation_flags(r) for r in raw_rows], dtype=np.float64).reshape(count, 2))
    corrected_without_object = hstack([full_matrix[:, keep], flags[:, :1]], format="csr")
    return {
        "legacy_full": full_matrix,
        "corrected_without_object": corrected_without_object,
        "corrected": hstack([corrected_without_object, flags[:, 1:]], format="csr"),
        "facts": reference_matrix,
        "facts_structure": full_matrix[:, blocks["sql_template_structure"] + facts],
        "facts_tfidf": full_matrix[:, blocks["sql_template_tfidf"] + facts],
        "facts_parameters": full_matrix[:, blocks["parameters"] + facts],
    }
