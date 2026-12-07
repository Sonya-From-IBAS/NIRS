"""Static admission of previously observed Superviz26 MySQL events.

The source class, trusted operation and any frozen prior votes are annotation
evidence. None is a detector input. A decision describes the recorded text,
not whether the server executed it or an incident succeeded. Never run the SQL.
"""
from collections import Counter
from decimal import Decimal, InvalidOperation
from functools import lru_cache
from hashlib import sha256
import re

import sqlglot
from sqlglot import exp
from sqlglot.errors import SqlglotError

from superviz_observed_parameters import PLACEHOLDER, SQL_TOKENS, recover_parameters


RUBRIC_VERSION = "superviz26-sql-only-review-v1.1"
_TIMING = {"SLEEP", "BENCHMARK"}
_SESSION = {"CURRENT_USER", "SESSION_USER", "SYSTEM_USER", "DATABASE", "VERSION"}
_ROOTS = (exp.Select, exp.SetOperation, exp.Insert, exp.Update, exp.Delete)


def _literal(node):
    while isinstance(node, exp.Paren):
        node = node.this
    sign = 1
    if isinstance(node, exp.Neg):
        sign, node = -1, node.this
    if not isinstance(node, exp.Literal):
        return None
    if node.is_string:
        return ("string", node.this) if sign == 1 else None
    try:
        return "number", Decimal(node.this) * sign
    except InvalidOperation:
        return None


def _constant_truth(node):
    """Only numeric comparisons or the exact same string; collation is unknown."""
    left, right = _literal(node.this), _literal(node.expression)
    if left is None or right is None or left[0] != right[0]:
        return None
    a, b = left[1], right[1]
    if left[0] == "string" and a != b:
        return None
    comparisons = {exp.EQ: a == b, exp.NEQ: a != b, exp.GT: a > b, exp.GTE: a >= b,
                   exp.LT: a < b, exp.LTE: a <= b}
    return comparisons.get(type(node))


def _parent(node):
    parent = node.parent
    while isinstance(parent, exp.Paren):
        parent = parent.parent
    return parent


def _pure_branch(node):
    return (isinstance(node, exp.Select) and node.args.get("from_") is None
            and bool(node.expressions) and node.find(exp.Column) is None)


def _profile(statements):
    root = statements[0]
    profile = Counter()
    profile["statement_count"] = len(statements)
    profile["row_filter"] = int(root.args.get("where") is not None)
    for statement in statements:
        for node in statement.walk():
            if isinstance(node, exp.Func):
                fn = node.name.upper() if isinstance(node, exp.Anonymous) else node.sql_name()
                profile["timing_call"] += int(fn in _TIMING)
                profile["server_identity"] += int(fn in _SESSION)
            if isinstance(node, exp.Table) and node.db.casefold() in {"information_schema", "performance_schema"}:
                profile["system_catalog"] += 1
            if isinstance(node, exp.SetOperation) and _pure_branch(node.expression):
                profile["constant_set_branch"] += 1
            if isinstance(node, (exp.EQ, exp.NEQ, exp.GT, exp.GTE, exp.LT, exp.LTE)):
                truth = _constant_truth(node)
                parent = _parent(node)
                if truth is not None and node.find_ancestor(exp.Where, exp.Having, exp.Join):
                    if ((truth and isinstance(parent, exp.Or)) or
                            (not truth and isinstance(parent, exp.And)) or
                            isinstance(parent, (exp.Where, exp.Having))):
                        profile["constant_scope_condition"] += 1
            if isinstance(node, exp.Subquery):
                profile["subquery"] += 1
    return profile


def _parse(sql):
    # sqlglot recovers certain unsupported commands as generic nodes. These
    # are outside the rubric even if parse() returns without raising.
    previous_was_bang = False
    for tok in SQL_TOKENS.finditer(sql):
        k, value = tok.lastgroup, tok.group()
        if ((k == "operator" and value in {"'", '"', "`"})
                or (k == "exec_comment" and value.startswith("/*!"))
                or (k in {"block_comment", "exec_comment"} and not value.endswith("*/"))):
            return None, "outside_supported_mysql_parse"
        if k in {"space", "line_comment", "block_comment", "exec_comment"}:
            continue
        # mysql-server 8.4 sql/sql_yacc.yy: the LIKE predicate uses
        # the 'not' production; the separate 'not2' production permits ! as a prefix.
        if previous_was_bang and k == "word" and value.upper() == "LIKE":
            return None, "malformed_mysql_bang_like"
        previous_was_bang = k == "operator" and value == "!"
    try:
        trees = [tree for tree in sqlglot.parse(sql, read="mysql",
                            error_level=sqlglot.ErrorLevel.RAISE) if tree is not None]
        if not trees or any(not isinstance(t, _ROOTS) for t in trees):
            return None, "outside_supported_mysql_parse"
        for tree in trees:
            if (isinstance(tree, exp.Insert) and isinstance(tree.this, exp.Schema)
                    and tree.this.expressions and isinstance(tree.expression, exp.Values)):
                column_count = len(tree.this.expressions)
                if any(isinstance(row, exp.Tuple) and len(row.expressions) != column_count
                       for row in tree.expression.expressions):
                    return None, "insert_explicit_columns_values_arity_mismatch"
        # A semicolon followed only by a comment can parse as exp.Semicolon;
        # it is conservative to withhold such an unverified second command.
        where = trees[0].args.get("where")
        filter_columns = {c.name.casefold() for c in where.find_all(exp.Column)} if where else set()
        return (trees[0].key, _profile(trees), filter_columns), None
    except (SqlglotError, RecursionError, ValueError):
        return None, "outside_supported_mysql_parse"


@lru_cache(maxsize=512)
def _template_profile(template):
    # Substitution is only used to read the trusted operation's syntax tree.
    # The complete scalar rendering is checked independently by recover_parameters.
    return _parse(PLACEHOLDER.sub("0", template))


def _visible_changes(text, original, current):
    prev_root, base, filter_columns = original
    root, observed, _ = current
    delta = observed - base
    tags = []
    if observed["statement_count"] > base["statement_count"]:
        tags.append("added_executable_statement")
    if delta["constant_set_branch"]:
        tags.append("added_constant_set_branch")
    if delta["timing_call"]:
        tags.append("added_timing_computation")
    if delta["system_catalog"]:
        tags.append("added_catalog_access")
    if delta["server_identity"] and delta["subquery"]:
        tags.append("added_server_identity_probe")
    if delta["constant_scope_condition"]:
        tags.append("executable_constant_changes_row_condition")
    if root == prev_root and root in {"update", "delete"} and base["row_filter"] and not observed["row_filter"]:
        for token in SQL_TOKENS.finditer(text):
            if token.lastgroup in {"line_comment", "block_comment"}:
                # The actual original filter column must follow WHERE in a
                # comment. A generic tail comment is insufficient evidence.
                words = re.findall(r"\w+", token.group().casefold())
                if "where" in words and filter_columns.intersection(words[words.index("where") + 1:]):
                    tags.append("comment_displaces_original_dml_filter")
                    break
    return sorted(tags)


def _decision(label, reason, mechanisms=()):
    return {"eligible": label is not None, "label": label, "basis": reason,
            "mechanisms": list(mechanisms), "rubric": RUBRIC_VERSION}


def review_event(row, prior_votes=None):
    """Return admission decision. `prior_votes` is a frozen SHA->ballot map.

    Required fields: sql_text, template_sql, source_label. Optional checks:
    sql_sha256, template_sha256, parameter_types. Unknown/contrary pre-existing
    judgements are withheld when a corresponding ballot exists.
    """
    sql, template, label = row["sql_text"], row.get("template_sql"), row["source_label"]
    if not isinstance(sql, str) or not sql.strip() or label not in {"legit", "sqli"}:
        return _decision(None, "missing_text_or_unknown_source_label")
    if not isinstance(template, str) or not template.strip():
        return _decision(None, "trusted_template_missing")
    key = sha256(sql.encode("utf-8")).hexdigest()
    if row.get("sql_sha256", key) != key:
        raise ValueError("Source SQL fingerprint disagrees with text")
    if "template_sha256" in row and sha256(template.encode("utf-8")).hexdigest() != row["template_sha256"]:
        raise ValueError("Trusted operation fingerprint disagrees with template")
    ballot = (prior_votes or {}).get(key)
    if ballot and any(ballot[side]["label"] != label for side in ("a", "b")):
        return _decision(None, "frozen_review_uncertain_or_disagrees")
    match = recover_parameters(sql, template, row.get("parameter_types"))["shape_matches"]
    if match is None:
        return _decision(None, "trusted_operation_not_comparable")
    if label == "sqli" and match:
        return _decision(None, "campaign_but_sql_remains_a_scalar_rendering")
    if label == "legit" and not match:
        return _decision(None, "source_control_changes_trusted_operation")
    original, _ = _template_profile(template)
    if original is None or original[1]["statement_count"] != 1:
        return _decision(None, "outside_supported_mysql_parse")
    current, issue = _parse(sql)
    if current is None:
        return _decision(None, issue)
    if label == "legit":
        # Truth of a genuine scalar parameter is allowed to vary. Its value
        # cannot introduce a statement, catalog reference, call or subquery.
        original_nodes, current_nodes = original[1].copy(), current[1].copy()
        original_nodes.pop("constant_scope_condition", None)
        current_nodes.pop("constant_scope_condition", None)
        if original[0] != current[0] or original_nodes != current_nodes:
            return _decision(None, "scalar_rendering_requires_profile_adjudication")
        return _decision("legit", "complete_trusted_scalar_rendering",
                         ["same_trusted_operation"])
    tags = _visible_changes(sql, original, current)
    if tags:
        return _decision("sqli", "campaign_and_visible_executable_change", tags)
    return _decision(None, "changed_text_without_sufficient_semantic_evidence")


def assess(sql_text, template_sql, source_label, *, parameter_types=None, previous_votes=None):
    """Direct text API; previous_votes, when present, is this text's ballot."""
    row = {"sql_text": sql_text, "template_sql": template_sql,
           "source_label": source_label, "parameter_types": parameter_types}
    votes = None
    if previous_votes is not None:
        key = sha256(sql_text.encode("utf-8")).hexdigest()
        if "key" in previous_votes and previous_votes["key"] != key:
            raise ValueError("Frozen review belongs to a different SQL text")
        votes = {key: previous_votes}
    result = review_event(row, votes)
    return {"accepted": result["eligible"], "sql_class": result["label"],
            "reason": result["basis"], "mechanisms": result["mechanisms"],
            "rubric": result["rubric"]}
