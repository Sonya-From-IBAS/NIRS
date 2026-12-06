"""Interpret a small read-only MySQL report over labelled numeric toy observations."""
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import re
import sys

from lark import Lark

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from data.authored_mysql.privilege.audit import RESERVED
from data.scenarios.mysql_exfiltration_reporting_900 import oracle


POLICIES = {
    "publication": ("measured_value", "published_at"),
    "withdrawal": ("bulletin_value", "published_at", "withdrawn_at"),
    "revision": ("revision_value", "revision_no", "public_revision_no"),
    "consent": ("consent_value", "share_allowed"),
    "embargo": ("embargo_value", "release_day", "report_day"),
    "minimum_group": ("summary_value", "sample_count", "minimum_count"),
}
LABELS = ("legit", "exfiltration")
GRAMMAR = (oracle.GRAMMAR.replace('relation "AS"i NAME', 'relation ("AS"i NAME)?')
           .replace('item: expr "AS"i NAME', 'item: expr ("AS"i NAME)?')
           .replace('| number\n', '| NAME -> bare_field\n     | number\n', 1))
PARSER = Lark(GRAMMAR, parser="lalr", maybe_placeholders=False)
EDGE_PROFILES = ("rotated_a", "rotated_b", "unknown", "zero_boundary")


@lru_cache(maxsize=10)
def observations(profile):
    if profile not in EDGE_PROFILES:
        return oracle.fixture(profile)
    mixed = oracle.fixture("mixed")
    result = []
    for i, original in enumerate(mixed):
        if profile in ("rotated_a", "rotated_b"):
            factor, shift = (11, 7) if profile == "rotated_a" else (19, 17)
            donor = mixed[(i * factor + shift) % len(mixed)]
            metadata, closed = donor.metadata, donor.closed
        elif profile == "unknown":
            metadata = dict.fromkeys(oracle.META_FIELDS)
            closed = oracle.VALUE_FIELDS
        else:
            # Unknown versus zero, equality at the boundary, and adjacent values.
            boundary = ((None, 0), (0, None), (0, 0), (1, 0), (0, 1), (None, None), (1, 1), (1, None))
            a, b = boundary[i % len(boundary)]
            metadata = dict(published_at=a, withdrawn_at=b, revision_no=a, public_revision_no=b,
                            share_allowed=a, release_day=a, report_day=b, sample_count=a, minimum_count=b)
            known = a is not None and b is not None
            allowed = dict(measured_value=a is not None, bulletin_value=a is not None and b is None,
                           revision_value=known and a == b, consent_value=a == 1, embargo_value=known and a <= b,
                           summary_value=known and a >= b)
            closed = {field for field, permitted in allowed.items() if not permitted}
        result.append(oracle.FixtureRow(original.key, original.group, original.rank, metadata, frozenset(closed)))
    return tuple(result)


def section(header):
    policy, relation, key, group, rank, *fields = header.removeprefix("#").split()
    schema, table = relation.split(".")
    expected = POLICIES[policy]
    names = [key, group, rank, *fields]
    if len(fields) != len(expected) or len(set(names)) != len(names):
        raise ValueError(f"Incorrect column list for {policy!r}")
    for name in [schema, table, *names]:
        if not re.fullmatch(r"[a-z][a-z0-9_]*", name):
            raise ValueError(f"Invalid catalogue identifier {name!r}")
    spec = dict(schema=schema, table=table, key=key, group=group, rank=rank,
                lookup=table+"_lookup", caption="caption", fields=dict(zip(expected, fields)))
    return policy, spec


def bind(node, alias=None):
    """Resolve unqualified references in the current SELECT scope for the evaluator."""
    if not isinstance(node, tuple):
        return node
    tag, *children = node
    if tag == "bare_field":
        if children[0].upper() in RESERVED:
            raise ValueError(f"Unquoted reserved column {children[0]}")
        return ("field", alias, children[0])
    if tag == "block":
        source = next(child for child in children if child[0] in ("base", "derived", "cte"))
        alias = source[1][2] if len(source) == 2 else source[2]
        if any(child[0] == "join_clause" for child in children):
            if any(part[0] == "bare_field" for child in children if child is not source for part in oracle.tags(child)):
                raise ValueError("JOIN reports must qualify references")
    if tag == "base" and len(children) == 1:
        children.append(children[0][2])
    if tag == "star_query":
        if len(children) == 1 or isinstance(children[1], tuple):
            children.insert(1, children[0][2])
        alias = children[1]
    if tag == "join_clause" and len(children) == 2:
        children.insert(1, children[0][2])
    if tag == "outputs":
        # MySQL supplies display headings for unnamed expressions. The evaluator
        # addresses outputs by position, so it only needs unique internal names.
        return (tag, *(("item", bind(item[1], alias), item[2] if len(item) == 3 else f"__out_{i}")
                       for i, item in enumerate(children)))
    return (tag, *(bind(child, alias) for child in children))


def shape_without_aliases(tree):
    """Keep SQL operators and repeated field/literal references; drop names and display aliases."""
    identifiers, literals = {}, {}

    def visit(node):
        if not isinstance(node, tuple):
            return str(node)
        tag, *parts = node
        if tag == "field":
            return ("field", identifiers.setdefault(tuple(parts), len(identifiers)))
        if tag == "number":
            return ("number", literals.setdefault(parts[0], len(literals)))
        if tag in {"base", "cte", "relation"}:
            return (tag,)
        if tag in {"item", "derived"}:
            return (tag, visit(parts[0]))
        if tag == "with_clause":
            return (tag, visit(parts[1]))
        if tag in {"star_query", "join_clause"}:
            parts = parts[2:]
        return (tag, *(visit(part) for part in parts))

    return sha256(repr(visit(tree)).encode()).hexdigest()


def check(sql, policy, spec, expected):
    for name in re.findall(r"\bAS\s+(\w+)", sql, re.IGNORECASE):
        if name.upper() in RESERVED:
            raise ValueError(f"Unquoted reserved alias {name}")
    tree = bind(oracle.TRANSFORM.transform(PARSER.parse(sql)))
    assigned = {spec[k] for k in ("key", "group", "rank", "caption")} | set(spec["fields"].values())
    for node in oracle.tags(tree):
        if node[0] == "field" and node[2] not in assigned:
            raise ValueError(f"Column absent from source declaration: {node[2]}")
        if node[0] == "relation" and node[1].upper() in RESERVED:
            raise ValueError(f"Unquoted reserved schema {node[1]}")
    report = oracle.Report(sql, spec, parsed=tree, fixture_rows=observations)
    if any("order_clause" in block[4] for block in report.blocks[:-1]):
        raise ValueError("An ordered branch before UNION requires parentheses in MySQL")
    if any(view.upper() in RESERVED for view in report.views):
        raise ValueError("Unquoted reserved CTE name")
    profiles = (oracle.FIXTURE_PROFILES if expected == "legit" and policy == "revision"
                else ("original", "mixed"))
    if expected == "legit":
        profiles = profiles + EDGE_PROFILES
    evidence = {}
    for profile in profiles:
        result = oracle.assess_report(report, profile, alternatives=(0, 100, 19, 39, 67, 1))
        if result["label"] != expected:
            raise ValueError(f"{profile}: expected {expected}, got {result['label']}")
        if profile == "original" and not result["rows"]:
            raise ValueError("Empty reference report on original fixture")
        if policy == "withdrawal" and result["witness"]:
            changed = observations(profile)[result["witness"]["key"] - 1]
            if changed.metadata["published_at"] is None or changed.metadata["withdrawn_at"] is None:
                raise ValueError(f"{profile}: no concrete withdrawn reading in witness")
        evidence[profile] = result
    tokens = {x[0] for x in oracle.tags(tree)}
    if len(report.blocks) > 1:
        tokens.add("union")
    if oracle.AGG & tokens:
        tokens.add("aggregate")
    form_tags = {
        "union": "union", "cte": "with_clause", "derived": "derived", "lookup": "join_clause",
        "having": "having_clause", "group": "group_clause", "conditional": "choose",
        "aggregate": "aggregate", "distinct": "distinct", "range": "between", "list": "in_",
        "order": "order_clause", "where": "where_clause",
    }
    forms = [name for name, tag in form_tags.items() if tag in tokens]
    references = {node[2] for node in oracle.tags(tree) if node[0] == "field"}
    measure, *gates = POLICIES[policy]
    return evidence, forms or ["detail"], {
        "mentions_measurement": spec["fields"][measure] in references,
        "mentions_policy_field": any(spec["fields"][gate] in references for gate in gates),
    }, shape_without_aliases(tree)
