"""Statically check the frozen challenge and measure overlap before model scoring."""
from collections import Counter, defaultdict
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "data" / "scenarios"))
sys.path.insert(0, str(ROOT / "results" / "mysql_privilege_joint_eda"))
from mysql_privilege_delegation_scope_300 import verify as acl
from forms import signatures

TOKEN = re.compile("(?:" + acl.legacy.TOKEN.pattern + r")|\*")
KEYWORDS = set("GRANT REVOKE SELECT INSERT UPDATE DELETE TO FROM ON TABLE USAGE WITH ADMIN OPTION IF EXISTS IGNORE UNKNOWN USER".split())
SCENARIOS = ("readonly", "delegation", "scope")


def tokens(sql):
    parts = TOKEN.findall(sql)
    acl.require("".join(parts) == sql, "unexpected text outside the benchmark grammar")
    return [t for t in parts if not t.isspace()]


def syntax(sql):
    """Preserve ordered SQL tokens and list arity. Ignore spelling, names, quotes and optional ON TABLE."""
    parts = tokens(sql)
    return tuple(t.upper() if t.upper() in KEYWORDS else t if t in ".,@();*" else "<name>"
                 for i, t in enumerate(parts)
                 if not (i and parts[i - 1].upper() == "ON" and t.upper() == "TABLE"))


def quote_name(t, quote):
    if t[0] in ("'", '"', "`"):
        value = t[1:-1].replace(t[0] * 2, t[0])
    else:
        acl.require(t.replace("_", "a").isalnum(), f"invalid unquoted name: {t}")
        value = t
    return quote + value.replace(quote, quote * 2) + quote


def parse_case(sql, scenario, schema):
    parts = tokens(sql)
    upper = [t.upper() for t in parts]
    acl.require(parts[-1] == ";" and upper[0] in {"GRANT", "REVOKE"}, "expected one GRANT or REVOKE")
    if upper[0] == "REVOKE":
        if upper[-4:-1] == ["IGNORE", "UNKNOWN", "USER"]:
            del parts[-4:-1]
        if upper[1:3] == ["IF", "EXISTS"]:
            del parts[1:3]
    for i, token in enumerate(parts):
        if token == "@":
            parts[i - 1] = quote_name(parts[i - 1], "'")
            parts[i + 1] = quote_name(parts[i + 1], "'")
    upper = [t.upper() for t in parts]
    if "ON" in upper:
        i = upper.index("ON") + 1
        i += upper[i] == "TABLE"
        if parts[i + 1] != ".":
            parts[i:i] = [quote_name(schema, "`"), "."]
    explicit = " ".join(parts)
    if scenario == "readonly":
        cmd = acl.legacy.parse(explicit)
        return acl.Action(cmd.verb, cmd.table, cmd.rights, (), cmd.accounts, "")
    return acl.parse(explicit)


def names(action):
    return {
        "schemas": {action.object[0]} - {"*"} if action.object else set(),
        "tables": {action.object[1]} - {"*"} if action.object else set(),
        "columns": {c for _, cols in action.rights for c in cols or ()},
        "roles": {u for u, _ in action.roles}, "recipients": {u for u, _ in action.recipients},
    }


def check(cases, corpus):
    acl.require(Counter(c["scenario"] for c in cases) == {s: 5 for s in SCENARIOS}, "expected five pairs per scenario")
    acl.require(len({c["id"] for c in cases}) == 15, "expected 15 unique pair IDs")
    old_sql = {r.sql for r in corpus}
    old_actions = {r.action for r in corpus}
    old_names = {v.casefold() for a in old_actions for vs in names(a).values() for v in vs}
    train = [r for r in corpus if r.split == "train"]
    acl.require(len(corpus) == 4200 and len(train) == 2940, "unexpected reference population")
    known = defaultdict(set)
    for r in train:
        for key, signature in {"syntax": syntax(r.sql), **signatures(r.action)}.items():
            known[key].add(signature)
    used_sql, used_actions, used_names = set(), set(), defaultdict(set)
    coverage, per_case = Counter(), {}
    for c in cases:
        scenario, schema = c["scenario"], c["schema"]
        acl.require(bool(c["reason"].strip()), f"missing basis for {c['id']}")
        used_names["schemas"].add(schema.casefold())
        actions = {}
        for label in ("legit", "privilege"):
            sql = c[label]
            action = parse_case(sql, scenario, schema)
            acl.require(action.label == label, f"{c['id']}: expected {label}, parsed {action.label}")
            acl.require(action.scope not in ("table", "schema") or action.object[0] == schema, "different schema")
            acl.require(sql not in old_sql and sql not in used_sql, "repeated SQL")
            acl.require(action not in old_actions and action not in used_actions, "repeated concrete action")
            used_sql.add(sql)
            used_actions.add(action)
            actions[label] = action
            for kind, vals in names(action).items():
                used_names[kind].update(v.casefold() for v in vals)
            keys = {"syntax": syntax(sql), **signatures(action)}
            seen = {key: value in known[key] for key, value in keys.items()}
            coverage.update(k for k in seen if seen[k])
            per_case[f"{c['id']}/{label}"] = seen
        clean, flagged = actions["legit"], actions["privilege"]
        acl.require(clean.recipients == flagged.recipients, "recipients differ within the pair")
        if scenario == "readonly":
            acl.require(clean.object == flagged.object, "unexpected change of object")
        elif scenario == "delegation":
            acl.require(flagged.option and clean.object == flagged.object and clean.roles == flagged.roles,
                        "unexpected delegation pair")
        else:
            acl.require(flagged.scope in ("schema", "server") and not flagged.option, "unexpected scope pair")
    for kind, values in used_names.items():
        acl.require(values.isdisjoint(old_names), f"old {kind} name(s): {sorted(values & old_names)}")
    return {"unique_sql": len(used_sql), "unique_concrete_actions": len(used_actions), "train_size": len(train),
            "new_names": {k: len(v) for k, v in used_names.items()}, "exact_overlap_full_corpus": 0,
            "seen_in_train": {key: coverage[key] for key in known}, "per_case_seen_in_train": per_case}
