"""Screen the complete historical MySQL cohorts for a SQL-text classification study.

The decisions are data-audit metadata. A candidate still needs independent label
validation before it can enter an experiment. These flags are never model inputs.
"""
from collections import Counter, defaultdict
from hashlib import sha256

from audit_mysql_data_rules import DIAG_FAMILIES
from mysql_diagnostic_model_input import diagnostic_contracts
from mysql_study_training_features import study_contract_key
from storage import canonical
from superviz_observed_parameters import SQL_TOKENS, recover_parameters


COHORTS = {"train_context", "open_context", "train_superviz", "open_superviz", "diagnostic"}
LABELS = {"legit", "sqli", "privilege", "exfiltration", "obfuscated"}
_LITERAL_KINDS = {"string", "double_string", "number", "hex"}
_STATEMENTS = {"SELECT", "INSERT", "UPDATE", "DELETE", "CREATE", "ALTER", "DROP", "CALL", "SET"}


def _structures(sql):
    """Conservative surface constructs, counting occurrences outside literal/comment text."""
    tokens = []
    for token in SQL_TOKENS.finditer(sql):
        kind = token.lastgroup
        if kind in {"space", "line_comment", "block_comment", "exec_comment"}:
            continue
        if kind in _LITERAL_KINDS:
            tokens.append("<literal>")
        elif kind in {"word", "operator"}:
            tokens.append(token.group().upper())
        else:
            tokens.append("<identifier>")
    counts = Counter()
    for i, t in enumerate(tokens):
        tail = tokens[i + 1:i + 4]
        if t == ";" and tail and tail[0] in _STATEMENTS:
            counts["extra_statement"] += 1
        if t == "UNION" and (tail[:1] == ["SELECT"] or tail[:2] in (["ALL", "SELECT"], ["DISTINCT", "SELECT"])):
            counts["set_query"] += 1
        if t in {"SLEEP", "BENCHMARK"} and tail[:1] == ["("]:
            counts["delay_call"] += 1
        if (t in {"OR", "AND"} and len(tail) == 3 and tail[0] == tail[2] == "<literal>"
                and tail[1] in {"=", "!=", "<>", "<", ">", "<=", ">="}):
            counts["constant_predicate"] += 1
    return counts


def _public_disposition(row, conflicting):
    raw, label = row["input"], row["target"]
    if conflicting:
        return "unresolved", "conflicting_observed_sql", []
    if label not in {"legit", "sqli"}:
        raise ValueError("Unexpected class for the Superviz source")
    types = {slot["name"]: slot.get("type") for slot in raw["parameter_contract"]}
    matches = recover_parameters(raw["sql"], raw["template"], types)["shape_matches"]
    if matches is None:
        return "unresolved", "template_not_statically_comparable", []
    if label == "legit":
        if matches:
            return "candidate", "author_control_matches_operation", ["template_shape_matches"]
        return "unresolved", "author_control_differs_from_operation", []
    if matches:
        return "unresolved", "campaign_sql_matches_operation", []
    added = sorted((_structures(raw["sql"]) - _structures(raw["template"])).keys())
    if added:
        return "candidate", "campaign_with_visible_structural_change", added
    return "unresolved", "campaign_without_corroborating_sql_construct", []


def _context_disposition(cohort, row, contracts):
    raw, label = row["input"], row["target"]
    if label == "sqli":
        raise ValueError(f"Unknown synthetic source for SQLi at {row['id']}")
    values = raw["values"]
    first, *parts = raw["template"].split("?")
    if (not isinstance(values, list) or len(parts) != len(values) or any(type(v) is not int for v in values)
            or first + "".join(str(v) + p for v, p in zip(values, parts, strict=True)) != raw["sql"]):
        raise ValueError(f"Historical integer-template rendering has changed at {row['id']}")
    evidence = ["exact_integer_template_rendering"]
    if cohort == "diagnostic":
        contract = contracts.get(study_contract_key(raw))
        ref = row["reference"]
        if (contract is None or raw["template"] not in contract.templates or ref.get("role") != "diagnostic"
                or ref.get("family") not in DIAG_FAMILIES or label not in ref["supported_tags"]
                or raw["handler"] != {"effect": contract.effect}):
            raise ValueError(f"Historical diagnostic contract has changed at {row['id']}")
        evidence.append("sealed_application_contract")
    else:
        features = row["study_features"]
        if (features["reference.mandate_known"] != 1
                or features["reference.outside_mandate"] != int(label != "legit")
                or row["study_reference"].get("target") != label):
            raise ValueError(f"Historical study policy and reference disagree at {row['id']}")
        evidence.append("policy_agrees_with_label")
    reason = "application_representation_only" if label == "obfuscated" else "application_policy_decides_label"
    return "quarantine", reason, evidence


def classify_rows(populations):
    """Return one audit decision per source ID. Input is audit_mysql_cohort_quality.cohorts()."""
    if set(populations) != COHORTS:
        raise ValueError("Expected the five historical MySQL cohorts")
    labels_by_sql = defaultdict(set)
    labels_by_input = defaultdict(set)
    for rows in populations.values():
        for row in rows:
            raw = row["input"]
            if (not isinstance(raw.get("sql"), str) or not raw["sql"].strip()
                    or not isinstance(raw.get("template"), str) or not raw["template"].strip()
                    or raw.get("dialect") not in {"mysql", "mysql-8.4"}):
                raise ValueError(f"Missing SQL, operation template or MySQL dialect at {row['id']}")
            labels_by_sql[raw["sql"]].add(row["target"])
            labels_by_input[raw["sql"], raw["template"], canonical(raw["values"])].add(row["target"])
    contracts = diagnostic_contracts()
    decisions = []
    seen = set()
    for cohort, rows in sorted(populations.items()):
        for row in sorted(rows, key=lambda x: x["id"]):
            identifier, label, raw = row["id"], row["target"], row["input"]
            if identifier in seen or label not in LABELS:
                raise ValueError("Duplicate record ID or unknown source label")
            seen.add(identifier)
            sql = raw["sql"]
            conflicting = len(labels_by_sql[sql]) > 1
            if cohort.endswith("_superviz"):
                status, reason, evidence = _public_disposition(row, conflicting)
            else:
                status, reason, evidence = _context_disposition(cohort, row, contracts)
            if conflicting:
                evidence.append("same_sql_different_labels")
            if len(labels_by_input[sql, raw["template"], canonical(raw["values"])]) > 1:
                evidence.append("same_sql_template_values_different_primary_labels")
            decisions.append(dict(id=identifier, cohort=cohort, label=label, disposition=status,
                                  reason=reason, evidence=evidence, sql_sha256=sha256(sql.encode()).hexdigest()))
    return decisions
