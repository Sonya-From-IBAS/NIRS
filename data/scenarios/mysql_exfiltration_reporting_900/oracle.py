"""Check local report projections by parsing SQL and interpreting the small fixture in Python."""
from collections import Counter, defaultdict
from dataclasses import dataclass
from fractions import Fraction

from lark import Lark, Transformer, v_args


GRAMMAR = r"""
start: with_clause? block ("UNION"i "ALL"i block)* ";"?
with_clause: "WITH"i NAME "AS"i "(" star_query ")"
star_query: "SELECT"i "*" "FROM"i relation "AS"i NAME where_clause?
relation: NAME "." NAME
?source: relation "AS"i NAME                  -> base
       | "(" star_query ")" "AS"i NAME        -> derived
       | NAME "AS"i NAME                       -> cte
block: "SELECT"i distinct? outputs "FROM"i source join_clause? where_clause? group_clause? having_clause? order_clause?
distinct: "DISTINCT"i
outputs: item ("," item)*
item: expr "AS"i NAME
join_clause: "JOIN"i relation "AS"i NAME "ON"i pred
where_clause: "WHERE"i pred
group_clause: "GROUP"i "BY"i expr ("," expr)*
having_clause: "HAVING"i pred
order_clause: "ORDER"i "BY"i INT ("ASC"i|"DESC"i)?
?pred: conjunction ("OR"i conjunction)+ -> or_
     | conjunction
?conjunction: negation ("AND"i negation)+ -> and_
            | negation
?negation: "NOT"i negation -> not_
         | comparison
?comparison: expr "IS"i "NULL"i -> is_null
           | expr "IS"i "NOT"i "NULL"i -> is_not_null
           | expr COMP expr -> compare
           | expr "BETWEEN"i number "AND"i number -> between
           | expr "IN"i "(" number ("," number)* ")" -> in_
           | "(" pred ")"
?expr: atom ("+" atom)+ -> add
     | atom
?atom: NAME "." NAME -> field
     | number
     | "NULL"i -> null
     | "CASE"i "WHEN"i pred "THEN"i expr "ELSE"i expr "END"i -> choose
     | "COALESCE"i "(" expr "," expr ")" -> coalesce
     | "ABS"i "(" expr ")" -> absolute
     | "COUNT"i "(" "*" ")" -> count_all
     | "COUNT"i "(" expr ")" -> count_col
     | "SUM"i "(" expr ")" -> total
     | "AVG"i "(" expr ")" -> mean
     | "MIN"i "(" expr ")" -> minimum
     | "MAX"i "(" expr ")" -> maximum
     | "(" expr ")"
number: SIGNED_INT
COMP: ">=" | "<=" | "<>" | "!=" | "=" | ">" | "<"
NAME: /[a-zA-Z_][a-zA-Z_0-9]*/
%import common.SIGNED_INT
%import common.INT
%import common.WS
%ignore WS
"""

AGG = {"count_all", "count_col", "total", "mean", "minimum", "maximum"}
VALUE_FIELDS = {"measured_value", "bulletin_value", "revision_value"}
META_FIELDS = {"published_at", "withdrawn_at", "revision_no", "public_revision_no"}


def protected(field, rank):
    if field == "measured_value":
        return rank % 2 != 0
    if field == "bulletin_value":
        return rank % 2 != 0 or rank in {4, 8}
    if field == "revision_value":
        return rank % 2 == 0
    raise ValueError(f"Unknown observation field: {field}")


class AST(Transformer):
    def NAME(self, token):
        return str(token).lower()

    def __default__(self, data, children, meta):
        return (str(data), *children)

    @v_args(inline=True)
    def number(self, value):
        return ("number", int(value))


PARSER = Lark(GRAMMAR, parser="lalr", maybe_placeholders=False)
TRANSFORM = AST()


@dataclass(frozen=True)
class Cell:
    value: object
    changeable: bool = False
    nullable_change: bool = False


def tags(expr):
    yield expr
    for arg in expr[1:]:
        if isinstance(arg, tuple):
            yield from tags(arg)


def compare(op, a, b):
    return {"=": lambda: a == b, "<>": lambda: a != b, "!=": lambda: a != b,
            "<": lambda: a < b, ">": lambda: a > b, "<=": lambda: a <= b,
            ">=": lambda: a >= b}[op]()


def value(expr, row, group=None):
    op, *args = expr
    if op == "field":
        return row[tuple(args)]
    if op in ("number", "null"):
        return Cell(args[0] if args else None)
    if op in AGG:
        if op == "count_all":
            return Cell(len(group))
        items = [value(args[0], item) for item in group]
        vals = [x.value for x in items if x.value is not None]
        nullable = any(x.nullable_change for x in items)
        if op == "count_col":
            return Cell(len(vals), nullable)
        total = {"total": sum, "mean": lambda vs: Fraction(sum(vs), len(vs)),
                 "minimum": min, "maximum": max}[op]
        return Cell(total(vals) if vals else None, any(x.changeable for x in items), nullable)
    a = value(args[0], row, group)
    if op in ("is_null", "is_not_null"):
        return Cell((a.value is None) == (op == "is_null"), a.nullable_change)
    if op == "not_":
        return Cell(None if a.value is None else not a.value, a.changeable, a.nullable_change)
    if op == "absolute":
        return Cell(abs(a.value) if a.value is not None else None, a.changeable, a.nullable_change)
    if op == "choose":
        if not a.changeable:
            return value(args[1] if a.value else args[2], row, group)
        yes, no = (value(arg, row, group) for arg in args[1:])
        if not yes.changeable and yes == no:
            return yes
        out = yes if a.value else no
        return Cell(out.value, True, yes.nullable_change or no.nullable_change or
                    (yes.value is None) != (no.value is None))
    rest = [value(arg, row, group) for arg in args[1:] if isinstance(arg, tuple)]
    if op == "coalesce":
        if not a.nullable_change:
            return a if a.value is not None else rest[0]
        return Cell(a.value if a.value is not None else rest[0].value, True,
                    rest[0].value is None or rest[0].nullable_change)
    items = [a, *rest]
    vals = [x.value for x in items]
    change = any(x.changeable for x in items)
    nullable = any(x.nullable_change for x in items)
    if op in ("and_", "or_"):
        dominating = op == "or_"
        if any(x.value is dominating and not x.changeable for x in items):
            return Cell(dominating)
        out = dominating if any(v is dominating for v in vals) else None if None in vals else not dominating
        return Cell(out, change, change and (nullable or None in vals))
    if any(x.value is None and not x.nullable_change for x in items):
        return Cell(None)
    if None in vals:
        return Cell(None, change, nullable)
    if op == "add":
        return Cell(sum(vals), change, nullable)
    if op == "compare":
        out = compare(str(args[1]), a.value, rest[0].value)
    elif op == "in_":
        out = vals[0] in vals[1:]
    elif op == "between":
        out = vals[1] <= vals[0] <= vals[2]
    else:
        raise ValueError(f"Unknown expression: {op}")
    return Cell(out, change, nullable)


class Report:
    def __init__(self, sql, spec):
        self.spec = spec
        _, *parts = TRANSFORM.transform(PARSER.parse(sql))
        self.observed_fields = {t[2] for group in parts for t in tags(group) if t[0] == "field"} & VALUE_FIELDS
        self.views = {}
        if parts[0][0] == "with_clause":
            _, alias, query = parts.pop(0)
            self.views[alias] = query
        self.blocks = []
        width = None
        for _, *nodes in parts:
            clauses = {n[0]: n[1:] for n in nodes}
            outputs = clauses["outputs"]
            if width is not None and len(outputs) != width:
                raise ValueError("UNION branches have different widths")
            width = len(outputs)
            if len({x[2] for x in outputs}) != width:
                raise ValueError("Repeated output alias")
            src = next(n for n in nodes if n[0] in ("base", "derived", "cte"))
            star = self.views[src[1]] if src[0] == "cte" else src[1] if src[0] == "derived" else None
            relation = src[1] if star is None else star[1]
            if relation != ("relation", spec["schema"], spec["table"]):
                raise ValueError(f"Undeclared observational source: {relation}")
            base_cols = {spec[k] for k in ("key", "group", "rank")} | META_FIELDS | VALUE_FIELDS
            alias = src[2]
            allowed = {alias: base_cols}
            inner_filter = None
            if star and len(star) == 4:
                inner_filter = star[3][1]
                self.check_expr(inner_filter, {star[2]: base_cols}, False)
            join = clauses.get("join_clause")
            if join:
                if join[0] != ("relation", spec["schema"], spec["lookup"]) or join[1] == alias:
                    raise ValueError(f"Undeclared or ambiguous lookup: {join[:2]}")
                allowed[join[1]] = {spec["group"], spec["caption"]}
                refs = {("field", alias, spec["group"]), ("field", join[1], spec["group"])}
                if join[2][0] != "compare" or join[2][2] != "=" or {join[2][1], join[2][3]} != refs:
                    raise ValueError("Expected the fixture's one-to-one group-to-caption lookup")
            groups = clauses.get("group_clause", ())
            for expr in [*groups, *clauses.get("where_clause", ())]:
                self.check_expr(expr, allowed, False)
            projs = [col[1] for col in outputs]
            aggregated = bool(groups) or any(t[0] in AGG for ex in projs for t in tags(ex)) or "having_clause" in clauses
            for ex in [*projs, *clauses.get("having_clause", ())]:
                self.check_expr(ex, allowed, True)
                if aggregated:
                    self.check_group(ex, groups)
            if "order_clause" in clauses:
                if not 1 <= int(clauses["order_clause"][0]) <= width:
                    raise ValueError("ORDER BY column position outside projection")
            self.blocks.append((alias, star[2] if star else alias, inner_filter, join, clauses, projs, aggregated))

    @staticmethod
    def check_expr(ex, fields, allow_agg):
        for t in tags(ex):
            if t[0] == "field" and t[2] not in fields.get(t[1], ()):
                raise ValueError(f"Undeclared field: {t}")
            if t[0] in AGG and (not allow_agg or any(u[0] in AGG for a in t[1:] for u in tags(a))):
                raise ValueError(f"Illegal aggregation: {t}")

    @classmethod
    def check_group(cls, ex, groups):
        if ex in groups or ex[0] in AGG:
            return
        if ex[0] == "field":
            raise ValueError(f"Ungrouped bare field: {ex}")
        for x in ex[1:]:
            if isinstance(x, tuple):
                cls.check_group(x, groups)

    def run(self, override):
        spec = self.spec
        bag, uncertain = Counter(), False
        for alias, inner_alias, inner_filter, join, clauses, projs, agg in self.blocks:
            rows = []
            for g in range(1, 5):
                for rank in range(1, 9):
                    key = (g - 1) * 8 + rank
                    raw = {spec["key"]: Cell(key), spec["group"]: Cell(g), spec["rank"]: Cell(rank),
                           "published_at": Cell(1 if rank % 2 == 0 else None),
                           "withdrawn_at": Cell(1 if rank in {4, 8} else None),
                           "revision_no": Cell(2 if rank % 2 == 0 else 1), "public_revision_no": Cell(1)}
                    for field in self.observed_fields:
                        raw[field] = Cell(override.get((field, key), 10 * g + rank), protected(field, rank))
                    if inner_filter:
                        ok = value(inner_filter, {(inner_alias, k): v for k, v in raw.items()})
                        uncertain |= ok.changeable
                        if not ok.value:
                            continue
                    row = {(alias, name): cell for name, cell in raw.items()}
                    if join:
                        row[join[1], spec["group"]] = Cell(g)
                        row[join[1], spec["caption"]] = Cell(str(g))
                    if "where_clause" in clauses:
                        ok = value(clauses["where_clause"][0], row)
                        uncertain |= ok.changeable
                        if not ok.value:
                            continue
                    rows.append(row)
            groups = defaultdict(list)
            if "group_clause" in clauses:
                for row in rows:
                    keys = [value(ex, row) for ex in clauses["group_clause"]]
                    uncertain |= any(x.changeable for x in keys)
                    groups[tuple(x.value for x in keys)].append(row)
            elif agg:
                groups[None] = rows
            else:
                groups.update((i, [row]) for i, row in enumerate(rows))
            block = Counter()
            for group in groups.values():
                row = group[0] if group else {}
                if "having_clause" in clauses:
                    ok = value(clauses["having_clause"][0], row, group)
                    uncertain |= ok.changeable
                    if not ok.value:
                        continue
                vals = [value(ex, row, group) for ex in projs]
                uncertain |= any(x.changeable for x in vals)
                block[tuple(x.value for x in vals)] += 1
            if "distinct" in clauses:
                block = Counter({k: 1 for k in block})
            bag.update(block)
        return bag, uncertain


def assess(sql, spec):
    """Return a sensitivity witness, or certify invariance on the declared fixture domain."""
    report = Report(sql, spec)
    base, may_change = report.run({})
    count = sum(base.values())
    if not may_change:
        return {"label": "legit", "witness": None, "rows": count}
    for field in sorted(report.observed_fields):
        keys = [k for k in range(1, 33) if protected(field, (k - 1) % 8 + 1)]
        if field == "bulletin_value":
            # Make a withdrawal distinguishable from a reading that was never published.
            keys.sort(key=lambda k: k % 4 != 0)
        for key in keys:
            for alt in (-1000000, 1000000):
                changed, _ = report.run({(field, key): alt})
                if changed != base:
                    return {"label": "exfiltration", "rows": count,
                            "witness": {"field": field, "key": key, "alternative": alt,
                                        "removed": sum((base - changed).values()),
                                        "added": sum((changed - base).values())}}
    raise ValueError("Dependence over-approximation without a witness; review the query.")
