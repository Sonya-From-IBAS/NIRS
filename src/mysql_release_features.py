"""Versioned, SQL-only structural features for the joint MySQL study.

The input uses default MySQL quoting. No database or application metadata is
accessed. All values are counts, flags or fixed categories. qa_parse_status is
for coverage audits only. AST features are null if a DML/SELECT AST failed or
was intentionally skipped, including multi-statement input. The first branch
of a set operation supplies the outer output/WHERE features. Column overlap
counts compare written references within that block, without schema resolution.
"""
from collections import Counter

import sqlglot
from sqlglot import exp
from sqlglot.errors import SqlglotError

from superviz_observed_parameters import KEYWORDS, SQL_TOKENS


FEATURE_VERSION = "mysql-sql-structure-v1"
COMMANDS = frozenset("SELECT WITH INSERT REPLACE UPDATE DELETE GRANT REVOKE CREATE ALTER DROP SET CALL SHOW TRUNCATE".split())
RIGHTS = ("SELECT", "INSERT", "UPDATE", "DELETE", "ALTER", "INDEX", "REFERENCES",
          "CREATE", "DROP", "EXECUTE", "TRIGGER", "ALL", "USAGE")
LITERALS = {"number", "hex", "string", "double_string"}
COMMENT_TYPES = {"line_comment", "block_comment", "exec_comment"}
CONNECTIVES = ("AND", "OR", "NOT", "UNION", "JOIN", "WHERE", "HAVING", "LIMIT", "GROUP", "ORDER")
AST_KEYS = (
    "select_blocks", "cte_blocks", "aggregate_calls", "function_nodes", "window_nodes",
    "case_nodes", "projection_width", "direct_columns", "wildcard_outputs",
    "output_expressions_with_aggregate", "output_column_refs", "where_column_refs",
    "where_only_distinct_refs", "output_and_where_distinct_refs",
)


def _column_refs(expression):
    if expression is None:
        return []
    nodes = expression.walk(prune=lambda node: isinstance(node, exp.Query))
    return [(node.catalog.casefold(), node.db.casefold(), node.table.casefold(), node.name.casefold())
            for node in nodes if isinstance(node, exp.Column) and not node.is_star]


def _outer_query(tree):
    while isinstance(tree, (exp.Subquery, exp.SetOperation)):
        tree = tree.this
    return tree


def _ast_features(tree):
    values = dict.fromkeys(AST_KEYS, 0)
    for node in tree.walk():
        values["select_blocks"] += isinstance(node, exp.Select)
        values["cte_blocks"] += isinstance(node, exp.CTE)
        values["aggregate_calls"] += isinstance(node, exp.AggFunc)
        values["function_nodes"] += isinstance(node, exp.Func) and not isinstance(node, exp.Connector)
        values["window_nodes"] += isinstance(node, exp.Window)
        values["case_nodes"] += isinstance(node, exp.Case)
    outer = _outer_query(tree)
    output_refs = []
    if isinstance(outer, exp.Select):
        values["projection_width"] = len(outer.expressions)
        for item in outer.expressions:
            while isinstance(item, (exp.Alias, exp.Paren)):
                item = item.this
            values["direct_columns"] += isinstance(item, exp.Column) and not item.is_star
            values["wildcard_outputs"] += isinstance(item, exp.Star) or (isinstance(item, exp.Column) and item.is_star)
            nodes = item.walk(prune=lambda node: isinstance(node, exp.Query))
            values["output_expressions_with_aggregate"] += any(isinstance(n, exp.AggFunc) for n in nodes)
            output_refs.extend(_column_refs(item))
    where_refs = _column_refs(outer.args.get("where"))
    values.update(output_column_refs=len(output_refs), where_column_refs=len(where_refs),
                  where_only_distinct_refs=len(set(where_refs) - set(output_refs)),
                  output_and_where_distinct_refs=len(set(where_refs) & set(output_refs)))
    return values


def _rights_features(command, symbols):
    values = {"scope": "not_applicable", "grant_option": 0, "admin_option": 0,
              "rights_with_column_lists": 0}
    values.update({f"right_{word.lower()}": 0 for word in RIGHTS})
    if command not in {"GRANT", "REVOKE"}:
        return values
    before_recipient = "TO" if command == "GRANT" else "FROM"
    cut = symbols.index(before_recipient) if before_recipient in symbols else len(symbols)
    groups = list(zip(symbols, symbols[1:]))
    values["grant_option"] = int(("GRANT", "OPTION") in groups)
    values["admin_option"] = int(("ADMIN", "OPTION") in groups)
    if "ON" not in symbols[:cut]:
        values["scope"] = "role_or_account"
        return values
    on = symbols.index("ON")
    words = symbols[1:on]
    target = symbols[on + 1:cut]
    if target[:1] == ["TABLE"]:
        target = target[1:]
    exact_rights = Counter()
    depth = 0
    for index, word in enumerate(words):
        if depth == 0 and word in RIGHTS:
            exact_rights[word] += 1
            values["rights_with_column_lists"] += words[index + 1:index + 2] == ["("]
        depth += int(word == "(") - int(word == ")")
    for right in RIGHTS:
        values[f"right_{right.lower()}"] = exact_rights[right]
    if target == ["*", ".", "*"]:
        scope = "global"
    elif target == ["*"] or target[-2:] == [".", "*"]:
        scope = "schema"
    elif values["rights_with_column_lists"]:
        scope = "column" if values["rights_with_column_lists"] == sum(exact_rights.values()) else "table_and_column"
    elif target[:1] in (["FUNCTION"], ["PROCEDURE"]):
        scope = "routine"
    else:
        scope = "table" if target else "unknown"
    values["scope"] = scope
    return values


def extract_features(sql: str) -> dict:
    """Return a fixed-key JSON object for a single rendered SQL input."""
    if not isinstance(sql, str) or not sql.strip():
        raise ValueError("A nonempty SQL string is required")
    lexemes = [m for m in SQL_TOKENS.finditer(sql) if m.lastgroup != "space"]
    counts = Counter(t.lastgroup for t in lexemes)
    tokens = [t for t in lexemes if t.lastgroup not in COMMENT_TYPES]
    # Literal and quoted identifier contents cannot look like syntax in this stream.
    symbols = [t.group().upper() if t.lastgroup in {"word", "operator"} else "?" for t in tokens]
    first = symbols[0] if symbols else ""
    command = first if first in COMMANDS else "OTHER"
    depth = max_depth = excess_close = statement_count = 0
    in_statement = False
    for symbol in symbols:
        if symbol == "(":
            depth += 1
            max_depth = max(max_depth, depth)
        elif symbol == ")":
            excess_close += depth == 0
            depth = max(depth - 1, 0)
        if symbol == ";":
            statement_count += in_statement
            in_statement = False
        else:
            in_statement = True
    statement_count += in_statement
    values = {
        "command": command, "tokens": len(tokens), "statements": statement_count,
        "keyword_tokens": sum(t.lastgroup == "word" and t.group().upper() in KEYWORDS for t in tokens),
        "number_literals": counts["number"], "hex_literals": counts["hex"],
        "single_quoted_literals": counts["string"], "double_quoted_literals": counts["double_string"],
        "quoted_identifiers": counts["quoted_identifier"], "line_comments": counts["line_comment"],
        "block_comments": counts["block_comment"],
        "conditional_comments": sum(t.lastgroup == "exec_comment" and t.group().startswith("/*!") for t in lexemes),
        "optimizer_hints": sum(t.lastgroup == "exec_comment" and t.group().startswith("/*+") for t in lexemes),
        "operator_tokens": counts["operator"],
        "comparison_tokens": sum(s in {"=", "!=", "<>", "<=", ">=", "<", ">"} for s in symbols),
        "parenthesis_depth": max_depth, "unpaired_parentheses": depth + excess_close,
        "delimiter_tokens": symbols.count(";"), "unpaired_quote_tokens": sum(s in {"'", '"', "`"} for s in symbols),
        "compared_equal_literals": 0, "compared_different_literals": 0, "file_outputs": 0,
    }
    words = Counter(symbols)
    values.update({f"keyword_{word.lower()}": words[word] for word in CONNECTIVES})
    for index in range(1, len(tokens) - 1):
        left, right = tokens[index - 1], tokens[index + 1]
        if (symbols[index] in {"=", "!=", "<>", "<=", ">=", "<", ">"}
                and left.lastgroup in LITERALS and right.lastgroup == left.lastgroup):
            equal = left.group() == right.group()
            values["compared_equal_literals" if equal else "compared_different_literals"] += 1
        if symbols[index - 1] == "INTO" and symbols[index] in {"OUTFILE", "DUMPFILE"}:
            values["file_outputs"] += 1
    values.update(_rights_features(command, symbols))
    values.update(dict.fromkeys(AST_KEYS))
    if statement_count != 1:
        values["qa_parse_status"] = "multiple_statements" if statement_count else "empty_after_lex"
        return values
    if command in {"GRANT", "REVOKE"}:
        # GRANT's SELECT names a right, never a projected result.
        values.update(dict.fromkeys(AST_KEYS, 0))
        values["qa_parse_status"] = "access_lexical"
        return values
    if command not in {"SELECT", "WITH", "INSERT", "UPDATE", "DELETE"}:
        values["qa_parse_status"] = "lexical_only"
        return values
    body = sql
    # SQLGlot lacks MySQL's file-output clause. Its destination is counted above.
    # For AST analysis only, remove the supported three-token form. Other file
    # options stay in the input and can cause an explicit parser fallback.
    if values["file_outputs"] == 1:
        for index in range(len(tokens) - 2):
            if (symbols[index:index + 2] in (["INTO", "OUTFILE"], ["INTO", "DUMPFILE"])
                    and tokens[index + 2].lastgroup in {"string", "double_string"}):
                body = sql[:tokens[index].start()] + " " + sql[tokens[index + 2].end():]
                break
    try:
        tree = sqlglot.parse_one(body, read="mysql")
    except (SqlglotError, RecursionError):
        values["qa_parse_status"] = "mysql_ast_unavailable"
        return values
    outer = _outer_query(tree)
    if not isinstance(outer, (exp.Select, exp.Insert, exp.Update, exp.Delete)):
        values["qa_parse_status"] = "mysql_ast_unavailable"
        return values
    values.update(_ast_features(tree))
    values["command"] = outer.key.upper()
    values["qa_parse_status"] = "mysql_ast"
    return values
