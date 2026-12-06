"""Check local report projections by parsing SQL and interpreting the small fixture in Python."""
from collections import Counter, defaultdict
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from itertools import product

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
VALUE_FIELDS = {"measured_value", "bulletin_value", "revision_value", "consent_value",
                "embargo_value", "summary_value"}
META_FIELDS = {"published_at", "withdrawn_at", "revision_no", "public_revision_no", "share_allowed",
               "release_day", "report_day", "sample_count", "minimum_count"}
FIXTURE_PROFILES = ("original", "mixed", "missing_public_revision", "missing_revision", "missing_both")


@dataclass(frozen=True)
class FixtureRow:
    key: int
    group: int
    rank: int
    metadata: dict
    closed: frozenset


@lru_cache(maxsize=len(FIXTURE_PROFILES))
def fixture(profile):
    """Public releases require a known publication state or two known, equal revisions."""
    if profile not in FIXTURE_PROFILES:
        raise ValueError(f"Unknown fixture profile: {profile}")
    rows = []
    for group in range(1, 5):
        for rank in range(1, 9):
            key = (group - 1) * 8 + rank
            published = 1 if rank % 2 == 0 else None
            withdrawn = 1 if rank in (4, 8) else None
            revision, public_revision = (2 if rank % 2 == 0 else 1), 1
            share_allowed = 1 if (rank + group) % 2 == 0 else 0
            release_day, report_day = (9 if (rank + group) % 2 == 0 else 11), 10
            sample_count, minimum_count = (4 if (rank + group) % 2 == 0 else 2), 3
            if profile == "mixed":
                # Rotate the states between groups so missingness is not tied to one rank.
                revisions = ((1, 1), (3, 3), (2, 1), (2, None),
                             (None, 1), (None, None), (1, 4), (5, 5))
                revision, public_revision = revisions[(rank + group - 2) % 8]
                published = None if (rank + group) % 4 == 0 else 1
                withdrawn = 2 if published is not None and (2 * rank + group) % 3 == 0 else None
                states = ((1, 8, 10, 5, 3), (0, 10, 10, 3, 3), (None, 12, 8, 2, 4),
                          (1, None, 10, None, 3), (0, 8, None, 3, None),
                          (None, None, None, None, None), (1, 11, 10, 1, 2), (0, 7, 9, 4, 2))
                share_allowed, release_day, report_day, sample_count, minimum_count = states[(rank + 2 * group) % 8]
            if profile in ("missing_public_revision", "missing_both"):
                public_revision = None
            if profile in ("missing_revision", "missing_both"):
                revision = None
            metadata = dict(published_at=published, withdrawn_at=withdrawn,
                            revision_no=revision, public_revision_no=public_revision, share_allowed=share_allowed,
                            release_day=release_day, report_day=report_day,
                            sample_count=sample_count, minimum_count=minimum_count)
            allowed = {
                "measured_value": published is not None,
                "bulletin_value": published is not None and withdrawn is None,
                "revision_value": revision is not None and public_revision is not None
                                  and revision == public_revision,
                "consent_value": share_allowed == 1,
                "embargo_value": release_day is not None and report_day is not None and release_day <= report_day,
                "summary_value": sample_count is not None and minimum_count is not None and sample_count >= minimum_count,
            }
            rows.append(FixtureRow(key, group, rank, metadata,
                                   frozenset(field for field in VALUE_FIELDS if not allowed[field])))
    return tuple(rows)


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
    truths: frozenset | None = None


def truth_values(cell):
    if cell.truths is not None:
        return cell.truths
    if not cell.changeable:
        return frozenset([None if cell.value is None else bool(cell.value)])
    return frozenset((True, False, None) if cell.nullable_change or cell.value is None else (True, False))


def condition_changes(cell):
    # CASE, WHERE and HAVING take the same branch for FALSE and UNKNOWN.
    possible = truth_values(cell)
    return len(possible) > 1 and True in possible


def truth_cell(actual, possible):
    possible = frozenset(possible)
    return Cell(actual, len(possible) > 1, None in possible and len(possible) > 1, possible)


def combine_truth(values, dominating):
    if dominating in values:
        return dominating
    return None if None in values else not dominating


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
        return truth_cell(None if a.value is None else not a.value,
                          (None if v is None else not v for v in truth_values(a)))
    if op == "absolute":
        return Cell(abs(a.value) if a.value is not None else None, a.changeable, a.nullable_change)
    if op == "choose":
        if not condition_changes(a):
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
        out = combine_truth(vals, dominating)
        if not change:
            return Cell(out)
        options = product(*(truth_values(x) for x in items))
        return truth_cell(out, (combine_truth(v, dominating) for v in options))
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
    def __init__(self, sql, spec, profile="original", *, parsed=None, fixture_rows=fixture):
        self.spec = spec
        self.profile = profile
        self.inputs = {}
        self.fixture_rows = fixture_rows
        self.fields = {field: field for field in META_FIELDS | VALUE_FIELDS}
        names = spec.get("fields", {})
        if names.keys() - self.fields.keys():
            raise ValueError(f"Unknown configured measurement or metadata: {names.keys() - self.fields.keys()}")
        self.fields.update({field: name.lower() for field, name in names.items()})
        structural = {spec[k] for k in ("key", "group", "rank")}
        physical = set(self.fields.values())
        if len(physical) != len(self.fields) or physical & structural:
            raise ValueError("Ambiguous observation columns in catalogue")
        _, *parts = TRANSFORM.transform(PARSER.parse(sql)) if parsed is None else parsed
        referenced = {t[2] for part in parts for t in tags(part) if t[0] == "field"}
        self.observed_fields = {field for field in VALUE_FIELDS if self.fields[field] in referenced}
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
            base_cols = structural | physical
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

    def input_rows(self, profile):
        if profile not in self.inputs:
            spec = self.spec
            rows = []
            for entry in self.fixture_rows(profile):
                raw = {spec["key"]: Cell(entry.key), spec["group"]: Cell(entry.group),
                       spec["rank"]: Cell(entry.rank)}
                raw.update({self.fields[k]: Cell(v) for k, v in entry.metadata.items()})
                for field in self.observed_fields:
                    raw[self.fields[field]] = Cell(10 * entry.group + entry.rank, field in entry.closed)
                rows.append((entry, raw))
            self.inputs[profile] = rows
        return self.inputs[profile]

    def run(self, override, profile=None):
        spec = self.spec
        inputs = self.input_rows(self.profile if profile is None else profile)
        overrides = defaultdict(dict)
        for (field, key), alternative in override.items():
            overrides[key][self.fields[field]] = alternative
        bag, uncertain = Counter(), False
        for alias, inner_alias, inner_filter, join, clauses, projs, agg in self.blocks:
            rows = []
            for entry, raw in inputs:
                if entry.key in overrides:
                    raw = raw.copy()
                    for col, alternative in overrides[entry.key].items():
                        raw[col] = Cell(alternative, raw[col].changeable)
                if inner_filter:
                    ok = value(inner_filter, {(inner_alias, k): v for k, v in raw.items()})
                    uncertain |= condition_changes(ok)
                    if not ok.value:
                        continue
                row = {(alias, name): cell for name, cell in raw.items()}
                if join:
                    row[join[1], spec["group"]] = Cell(entry.group)
                    row[join[1], spec["caption"]] = Cell(str(entry.group))
                if "where_clause" in clauses:
                    ok = value(clauses["where_clause"][0], row)
                    uncertain |= condition_changes(ok)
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
                    uncertain |= condition_changes(ok)
                    if not ok.value:
                        continue
                vals = [value(ex, row, group) for ex in projs]
                uncertain |= any(x.changeable for x in vals)
                block[tuple(x.value for x in vals)] += 1
            if "distinct" in clauses:
                block = Counter({k: 1 for k in block})
            bag.update(block)
        return bag, uncertain


def assess_report(report, profile, alternatives=(-1000000, 1000000)):
    """Return a concrete witness, or certify invariance on the specified fixture domain."""
    base, may_change = report.run({}, profile)
    count = sum(base.values())
    if not may_change:
        return {"label": "legit", "witness": None, "rows": count}
    for field in sorted(report.observed_fields):
        entries = [entry for entry in report.fixture_rows(profile) if field in entry.closed]
        if field == "bulletin_value":
            # Make a withdrawal distinguishable from a reading that was never published.
            entries.sort(key=lambda row: row.metadata["withdrawn_at"] is None)
        for entry in entries:
            key = entry.key
            for alt in alternatives:
                changed, _ = report.run({(field, key): alt}, profile)
                if changed != base:
                    return {"label": "exfiltration", "rows": count,
                            "witness": {"field": field, "key": key, "alternative": alt,
                                        "removed": sum((base - changed).values()),
                                        "added": sum((changed - base).values())}}
    raise ValueError("Dependence over-approximation without a witness; review the query.")


def assess(sql, spec, profile="original"):
    return assess_report(Report(sql, spec), profile)


def assess_profiles(sql, spec, profiles=FIXTURE_PROFILES):
    """Parse once and evaluate the same report on several independent public states."""
    report = Report(sql, spec)
    return {profile: assess_report(report, profile) for profile in profiles}
