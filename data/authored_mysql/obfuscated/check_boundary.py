"""Statically check the finite, hand-authored MySQL examples in boundary_10.json."""

import json
import operator
import sys
from collections import defaultdict
from pathlib import Path

import sqlglot
from sqlglot import exp

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))
from sql_views import views


FIXTURES = Path(__file__).with_name("boundary_10.json")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def parse_query(sql):
    statements = sqlglot.parse(sql, read="mysql")
    require(len(statements) == 1 and isinstance(statements[0], exp.Select), "expected one SELECT")
    query = statements[0]
    require(len(list(query.find_all(exp.Query))) == 1, "unexpected nested query")
    allowed = {"expressions", "from_", "group", "order"}
    require(all(key in allowed or not value for key, value in query.args.items()), "unsupported SELECT clause")
    require(len(query.expressions) == 1 and isinstance(query.expressions[0], exp.Alias),
            "expected one output expression with an alias")
    sources = list(query.find_all(exp.Table))
    require(len(sources) == 1 and query.args.get("from_") and query.args["from_"].this is sources[0]
            and isinstance(sources[0].this, exp.Identifier) and set(sources[0].args) == {"this"},
            "expected one unqualified source table")
    require(all(not col.table for col in query.find_all(exp.Column)), "expected unqualified input columns")
    allowed_nodes = STRICT.keys() | {"identifier", "column", "literal", "null", "paren", "sum", "is",
                                     "if", "case", "coalesce", "elt", "cast", "datatype", "nullif", "anonymous"}
    for node in query.expressions[0].this.walk():
        require(node.key in allowed_nodes, f"unsupported expression {node.key}")
        if isinstance(node, exp.Anonymous):
            require(node.name.upper() == "FIELD", f"unsupported function {node.name}")
    group = query.args.get("group")
    order = query.args.get("order")
    if group or order:
        require(group and order and set(group.args) == {"expressions"}
                and len(group.expressions) == len(order.expressions) == 1,
                "expected GROUP BY aisle ORDER BY aisle")
        key = group.expressions[0]
        sort = order.expressions[0]
        require(isinstance(key, exp.Column) and key.name == "aisle" and not key.table
                and sort.this == key and not sort.args.get("desc") and isinstance(query.expressions[0].this, exp.Sum),
                "expected SUM grouped and sorted by aisle")
    else:
        require(not query.find(exp.AggFunc), "ungrouped aggregate")
    return query


def substring(text, start, length):
    offset = start - 1 if start > 0 else len(text) + start
    return text[offset:offset + max(length, 0)] if start and offset >= 0 else ""


def quotient(a, b):
    if b == 0:
        return None
    return (abs(a) // abs(b)) * (-1 if (a < 0) != (b < 0) else 1)


def lpad(text, width, fill):
    if width < 0 or (width > len(text) and not fill):
        return None
    if width <= len(text):
        return text[:width]
    return (fill * (width - len(text)))[:width - len(text)] + text


# These operations propagate NULL from any input. The fixtures use integers
# for arithmetic, character strings for text, and positive MOD divisors.
STRICT = {
    "add": operator.add, "sub": operator.sub, "mul": operator.mul, "neg": operator.neg,
    "intdiv": quotient, "mod": lambda a, b: a - b * quotient(a, b) if b else None,
    "lower": str.lower, "trim": lambda text: text.strip(" "), "length": len,
    "substring": substring, "concat": lambda *items: "".join(items),
    "reverse": lambda text: text[::-1], "repeat": operator.mul, "greatest": max,
    "left": lambda text, n: text[:max(n, 0)], "right": lambda text, n: text[-n:] if n > 0 else "",
    "pad": lpad,
}


def value(node, row, group):
    def read(child):
        return value(child, row, group)

    kind = node.key
    if kind == "literal":
        return node.this if node.is_string else int(node.this)
    if kind == "column":
        return row[node.name]
    if kind == "null":
        return None
    if kind == "paren":
        return read(node.this)
    if kind == "sum":
        items = [value(node.this, item, None) for item in group]
        known = [item for item in items if item is not None]
        return sum(known) if known else None
    if kind == "is":
        require(isinstance(node.expression, exp.Null), "expected IS NULL")
        return read(node.this) is None
    if kind == "if":
        return read(node.args["true"] if read(node.this) else node.args["false"])
    if kind == "case":
        selector = read(node.this) if node.this is not None else None
        for branch in node.args["ifs"]:
            condition = read(branch.this)
            if node.this is not None:
                condition = selector is not None and selector == condition
            if condition:
                return read(branch.args["true"])
        return read(node.args["default"]) if node.args.get("default") is not None else None
    if kind == "coalesce":
        return next((item for item in map(read, node.iter_expressions()) if item is not None), None)
    if kind == "nullif":
        item = read(node.this)
        return None if item == read(node.expression) else item
    if kind == "anonymous":  # FIELD on the fixture's lowercase ASCII movement labels.
        item, *choices = map(read, node.expressions)
        return choices.index(item) + 1 if item is not None and item in choices else 0
    if kind == "elt":
        index = read(node.this)
        return read(node.expressions[index - 1]) if index is not None and 1 <= index <= len(node.expressions) else None
    if kind == "cast":
        target = node.args["to"].this
        converters = {exp.DataType.Type.CHAR: str, exp.DataType.Type.UBIGINT: int}
        require(target in converters, f"unsupported CAST target {target}")
        item = read(node.this)
        return converters[target](item) if item is not None else None
    require(kind in STRICT, f"unsupported expression {kind}")
    if kind == "pad":
        require(node.args["is_left"], "expected LPAD")
    if kind == "length":
        require(not node.args.get("binary"), "expected CHAR_LENGTH")
    if kind == "trim":
        require(not node.args.get("position") and not node.expression, "expected plain TRIM")
    items = list(map(read, node.iter_expressions()))
    return None if None in items else STRICT[kind](*items)


def output(query, rows):
    expr = query.expressions[0].this
    if not query.args.get("group"):
        return [value(expr, row, None) for row in rows]
    groups = defaultdict(list)
    for row in rows:
        groups[row["aisle"]].append(row)
    keys = sorted(groups, key=lambda key: (key is not None, key))
    return [value(expr, groups[key][0], groups[key]) for key in keys]


def check(pairs):
    require(isinstance(pairs, list) and pairs, "expected a nonempty list of pairs")
    seen_ids, seen_sql = set(), {}
    masked = {"clear_sql": set(), "obfuscated_sql": set()}
    cases = references = longer = more_functions = 0
    for pair in pairs:
        pair_id = pair["id"]
        try:
            require(all(isinstance(pair[key], str) and pair[key].strip() for key in ("task", "evidence")),
                    "missing task or evidence")
            require(pair_id not in seen_ids, "duplicate ID")
            seen_ids.add(pair_id)
            for field in ("clear_sql", "obfuscated_sql"):
                sql = pair[field]
                require(sql not in seen_sql, f"{field} duplicates {seen_sql.get(sql)}")
                seen_sql[sql] = f"{pair_id}.{field}"
                masked[field].add(views(sql)["masked"])
            clear, obscured = [parse_query(pair[field]) for field in ("clear_sql", "obfuscated_sql")]
            require(clear.find(exp.Table) == obscured.find(exp.Table), "source table differs")
            require(clear.expressions[0].alias == obscured.expressions[0].alias, "output name differs")
            require(clear.args.get("group") == obscured.args.get("group"), "grouping differs")
            require(isinstance(pair["cases"], list) and pair["cases"], "missing cases")
            for number, case in enumerate(pair["cases"], 1):
                for label, query in (("clear_sql", clear), ("obfuscated_sql", obscured)):
                    actual = output(query, case["rows"])
                    require(actual == case["expected"],
                            f"case {number} {label}: expected {case['expected']!r}, got {actual!r}")
                cases += 1
                references += len(case["expected"])
            longer += len(pair["obfuscated_sql"]) > len(pair["clear_sql"])
            more_functions += sum(1 for _ in obscured.find_all(exp.Func)) > sum(1 for _ in clear.find_all(exp.Func))
        except (ValueError, KeyError, TypeError, ArithmeticError, sqlglot.errors.SqlglotError) as exc:
            raise ValueError(f"{pair_id}: {exc}") from exc
    positives = [len(pair["obfuscated_sql"]) for pair in pairs]
    negatives = [len(pair["clear_sql"]) for pair in pairs]
    wins = sum((p > n) + 0.5 * (p == n) for p in positives for n in negatives)
    return {"pairs": len(pairs), "queries": len(seen_sql), "row_sets": cases, "expected_values": references,
            "obfuscated_longer": longer, "obfuscated_more_ast_functions": more_functions,
            "raw_length_auc": wins / (len(positives) * len(negatives)),
            "masked_cross_label_collisions": len(masked["clear_sql"] & masked["obfuscated_sql"])}


if __name__ == "__main__":
    try:
        require(sqlglot.__version__ == "30.38.0", "requires sqlglot==30.38.0")
        print(json.dumps(check(json.loads(FIXTURES.read_text(encoding="utf-8"))), indent=2))
    except (OSError, ValueError, KeyError) as exc:
        sys.exit(str(exc))
