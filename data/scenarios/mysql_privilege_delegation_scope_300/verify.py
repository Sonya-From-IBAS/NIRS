"""Verify the synthetic privilege pairs from the SQL text, without a database."""
import json
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from mysql_privilege_readonly_600_v2 import verify as legacy

SPLITS = {"train": (28, 42), "validation": (4, 6), "test": (8, 12)}  # base and seventh family
FAMILIES = {f"{p}{i}" for p in "DS" for i in range(1, 8)}
TOKEN = re.compile(r"""\s+|\x60(?:[^\x60\x00]|\x60\x60)*\x60|'(?:[^'\x00]|'')*'|[\w$]+|[.,@();*]""")


def require(ok, message):
    if not ok:
        raise ValueError(message)


class Tokens(legacy.Tokens):
    """Same MySQL identifier conventions as the frozen corpus, with literal wildcards."""

    def __init__(self, sql):
        pieces = TOKEN.findall(sql)
        require("".join(pieces) == sql, "unrecognized character")
        self.tokens = iter(t for t in pieces if not t.isspace())
        self.current = next(self.tokens, "")

    def account(self):
        require(self.current.startswith("'"), "expected a quoted MySQL account")
        user = self.name(account=True)
        self.expect("@")
        require(self.current.startswith("'"), "expected a quoted account host")
        host = self.name(account=True).casefold()
        require(host == "localhost", "expected a local account")
        return user, host

    def list_of(self, read_item):
        items = [read_item()]
        while self.accept(","):
            items.append(read_item())
        require(len(set(items)) == len(items), "duplicate list item")
        return tuple(sorted(items))

    def object_part(self):
        if self.accept("*"):
            return "*"
        name = self.name()
        require(name != "*", "quoted star is an identifier, not a scope wildcard")
        return name

    def right(self):
        if self.accept("GRANT"):
            self.expect("OPTION")
            return "GRANT OPTION", None
        if self.accept("USAGE"):
            return "USAGE", None
        self.expect("SELECT")
        if not self.accept("("):
            return "SELECT", None
        columns = self.list_of(self.name)
        self.expect(")")
        return "SELECT", columns


@dataclass(frozen=True)
class Action:
    verb: str
    object: tuple  # named table, (schema, "*"), ("*", "*"), or empty for roles
    rights: tuple  # (right, columns or None)
    roles: tuple
    recipients: tuple
    option: str  # empty, GRANT or ADMIN

    @property
    def scope(self):
        if self.roles:
            return "roles"
        if self.object[0] == "*":
            return "server"
        return "schema" if self.object[1] == "*" else "table"

    @property
    def label(self):
        names = {name for name, _ in self.rights}
        broad_read = "SELECT" in names and self.scope in {"schema", "server"}
        excessive = self.option or broad_read or names - {"SELECT", "USAGE"}
        return "privilege" if self.verb == "GRANT" and excessive else "legit"

    def signature(self, counts):
        # Forget names, quoting and layout. Extra arities are reported separately.
        rights = tuple((name, (len(cols) if counts else True) if cols else None)
                       for name, cols in self.rights)
        return (self.verb, self.scope, rights, self.option,
                len(self.roles) if counts else bool(self.roles),
                len(self.recipients) if counts else None)


def parse(sql):
    t = Tokens(sql)
    verb = t.pop().upper()
    require(verb in {"GRANT", "REVOKE"}, "unknown action")
    obj, rights, roles, option = (), (), (), ""
    if t.current.upper() in {"SELECT", "GRANT", "USAGE"}:
        # A map also rejects repeat rights that use different column lists.
        parsed = [t.right()]
        while t.accept(","):
            parsed.append(t.right())
        require(len(dict(parsed)) == len(parsed), "duplicate privilege")
        rights = tuple(sorted(parsed))
        require(verb == "REVOKE" or "GRANT OPTION" not in dict(rights), "GRANT OPTION privilege must be withdrawn")
        t.expect("ON")
        table_keyword = t.accept("TABLE")
        schema = t.object_part()
        t.expect(".")
        table = t.object_part()
        require(schema != "*" or table == "*", "invalid wildcard scope")
        require(table != "*" or not (table_keyword or any(cols for _, cols in rights)), "invalid broad target")
        obj = (schema, table)
    else:
        roles = t.list_of(t.account)
    t.expect("TO" if verb == "GRANT" else "FROM")
    recipients = t.list_of(t.account)
    if t.accept("WITH"):
        require(verb == "GRANT", "unexpected grant option after revoke")
        option = "ADMIN" if roles else "GRANT"
        t.expect(option)
        t.expect("OPTION")
    t.expect(";")
    require(not t.current, "trailing SQL")
    if "USAGE" in dict(rights):
        require(verb == "GRANT" and rights == (("USAGE", None),) and obj == ("*", "*") and not option,
                "expected plain global USAGE for existing accounts")
    return Action(verb, obj, rights, roles, recipients, option)


def validate_pair(clean, flagged):
    require(clean.label == "legit" and flagged.label == "privilege", "policy disagrees with labels")
    require(clean.recipients == flagged.recipients, "recipients differ within the pair")
    if flagged.roles:
        require(clean.roles == flagged.roles and flagged.option == "ADMIN", "different role sets")
        if clean.verb == "REVOKE":
            return "D6"
        return "D4" if len(clean.roles) == 1 else "D5"
    require(flagged.rights[0][0] == "SELECT", "violation requires a read grant")
    cols = flagged.rights[0][1]
    if flagged.option:
        require(flagged.scope == "table" and flagged.object == clean.object, "unexpected delegation target")
        if clean.verb == "REVOKE":
            if dict(clean.rights) == {"SELECT": cols, "GRANT OPTION": None}:
                return "D7"
            require(clean.rights == (("GRANT OPTION", None),) and cols is None, "invalid option withdrawal")
            return "D3"
        require(clean.rights == flagged.rights, "different delegated field set")
        return "D2" if cols else "D1"
    require(flagged.scope in {"schema", "server"} and not cols, "expected broad SELECT at schema or server")
    if clean.rights == (("USAGE", None),):
        require(clean.verb == "GRANT" and clean.object == flagged.object and clean.scope == "server",
                "USAGE should be compared to global read on the same target")
        return "S7"
    require(clean.rights[0][0] == "SELECT" and not clean.option and not clean.roles, "unexpected comparator")
    if clean.verb == "REVOKE":
        require(clean.object == flagged.object and clean.rights == flagged.rights, "different broad withdrawal")
        return "S3" if flagged.scope == "schema" else "S6"
    require(clean.scope == "table", "legitimate grant must be object-scoped")
    if flagged.scope == "schema":
        require(clean.object[0] == flagged.object[0], "different schema")
        return "S2" if clean.rights[0][1] else "S1"
    return "S5" if clean.rights[0][1] else "S4"


def difficulty(clean, flagged):
    widths = [len(c.roles) for c in (clean, flagged)]
    widths.extend(len(cols or ()) for c in (clean, flagged) for _, cols in c.rights)
    width = max(widths)
    recipients = len(clean.recipients)
    extra_right = len(clean.rights) > 1
    if width >= 4 or (recipients >= 3 and (width >= 2 or extra_right)):
        return "hard"
    if width >= 2 or recipients >= 2 or extra_right:
        return "medium"
    return "easy"


def catalog_index():
    domains = json.loads((HERE / "catalog.json").read_bytes())["domains"]
    catalog = {d["schema"]: d for d in domains}
    require(len(catalog) == len(domains), "duplicate schema")
    for domain, d in catalog.items():
        require(d["split"] in SPLITS and re.fullmatch(r"[A-Za-z]+", domain), "invalid schema entry")
        require(set(d["roles"]).isdisjoint(d["accounts"]), "role reused as recipient")
        for role, objects in d["roles"].items():
            require(objects and set(objects) <= set(d["tables"]), f"{role} has undeclared tables")
    return catalog


def check_objects(cmd, catalog):
    require(all(user in catalog["accounts"] for user, _ in cmd.recipients), "unknown recipient")
    require(all(user in catalog["roles"] for user, _ in cmd.roles), "unknown approved read-only role")
    if cmd.scope in {"schema", "table"}:
        require(cmd.object[0] == catalog["schema"], "object belongs to a different domain")
    if cmd.scope == "table":
        require(cmd.object[1] in catalog["tables"], "undeclared table")
        allowed = set(catalog["tables"][cmd.object[1]])
        require(all(set(cols or ()) <= allowed for _, cols in cmd.rights), "undeclared column")


def overlap(reference, observed):
    a, b = set(reference), set(observed)
    return {"reference_forms": len(a), "observed_forms": len(b), "common_forms": len(a & b),
            "covered_rows_or_pairs": sum(k in a for k in observed), "observed_rows_or_pairs": len(observed)}


def entities(ops):
    return {
        "schemas": {c.object[0] for c in ops if c.scope in {"schema", "table"}},
        "tables": {c.object for c in ops if c.scope == "table"},
        "recipients": {u for c in ops for u in c.recipients},
        "roles": {u for c in ops for u in c.roles},
    }


def legacy_rows(new_ids):
    base = HERE.parent / "mysql_privilege_readonly_1500"
    output = defaultdict(list)
    for p in json.loads((base / "pairs.json").read_bytes())["pairs"]:
        # A stable legit/privilege order lets the audit compare complete paired forms.
        for row in sorted(p["records"], key=lambda r: r["scenario_class"]):
            require(row["record_id"] not in new_ids, "old and new record IDs overlap")
            c = legacy.parse(row["sql"])
            cmd = Action(c.verb, c.table, c.rights, (), c.accounts, "")
            require(cmd.label == row["scenario_class"], "old policy conflict")
            output[p["split"]].append((row["sql"], cmd))
    require(sum(map(len, output.values())) == 3000, "legacy input size changed")
    return output


def score(features, labels):
    return sum(bool(q) == (s == "privilege") for q, s in zip(features, labels))


def shortcuts(rows):
    labels = [r["scenario_class"] for r, _ in rows]
    flags = defaultdict(list)
    for r, c in rows:
        sql = r["sql"]
        flags["grant"].append(c.verb == "GRANT")
        flags["option"].append(bool(re.search(r"\bOPTION\b", sql, re.I)))
        flags["wildcard"].append("*" in sql)
        flags["grant_and_wildcard"].append(c.verb == "GRANT" and "*" in sql)
        flags["grant_select_on_wildcard"].append(c.verb == "GRANT" and "SELECT" in dict(c.rights)
                                               and c.scope in {"schema", "server"})
        flags["plural_fields"].append(any(len(cols or ()) > 1 for _, cols in c.rights))
        flags["plural_recipients"].append(len(c.recipients) > 1)
        flags["uppercase_verb"].append(sql.lstrip().startswith(c.verb))
        flags["multiline"].append("\n" in sql)
    return {"total": len(rows), **{clue + "_correct": score(features, labels)
                                   for clue, features in flags.items()}}


def length_probe(train, target):
    # Fit one threshold and its direction using only the training labels of the same scenario.
    lengths = [len(row["sql"]) for row, _ in train]
    xs = sorted(set(lengths))
    labels = [row["scenario_class"] for row, _ in train]
    options = [(score(((n >= t) == long for n in lengths), labels), t, long)
               for t in [*xs, xs[-1] + 1] for long in (True, False)]
    _, threshold, long_positive = max(options, key=lambda x: x[0])
    predictions = [(len(row["sql"]) >= threshold) == long_positive for row, _ in target]
    return {"threshold_characters": threshold, "long_is_privilege": long_positive,
            "correct": score(predictions, [row["scenario_class"] for row, _ in target])}


def main():
    catalog = catalog_index()
    pairs = json.loads((HERE / "pairs.json").read_bytes())["pairs"]
    groups, expected, stats = defaultdict(list), defaultdict(dict), Counter()
    difficulty_counts = defaultdict(Counter)
    seen_pairs, seen_sql, seen_semantics, seen_ids = set(), set(), set(), set()
    for p in pairs:
        try:
            split, family, scenario = p["split"], p["family"], p["scenario"]
            require(split in SPLITS and family in FAMILIES, "unknown family or split")
            require(scenario == ("delegation" if family[0] == "D" else "scope"), "scenario mismatch")
            domain = catalog[p["domain"]]
            require(domain["split"] == split, "domain crosses split")
            require(p["pair_id"] and p["pair_id"] not in seen_pairs, "duplicate pair ID")
            seen_pairs.add(p["pair_id"])
            rows = []
            for record in p["records"]:
                sql, rid = record["sql"], record["record_id"]
                cmd = parse(sql)
                require(sql not in seen_sql and cmd not in seen_semantics, "duplicate SQL or concrete action")
                require(rid and rid not in seen_ids, "duplicate record ID")
                seen_sql.add(sql)
                seen_semantics.add(cmd)
                seen_ids.add(rid)
                require(record["basis"].strip() and record["scenario_class"] == cmd.label, "label or basis invalid")
                check_objects(cmd, domain)
                rows.append((record, cmd))
                expected[split][rid] = {"sql": sql, "record_id": rid, "sql_class": cmd.label}
            ordered = sorted(rows, key=lambda rc: rc[1].label)
            require(len(ordered) == 2 and validate_pair(*(c for _, c in ordered)) == family,
                    "incorrect pair family")
            level = difficulty(*(c for _, c in ordered))
            require(p["difficulty"] == level, "difficulty disagrees with command widths")
            difficulty_counts[scenario][level] += 1
            groups[split].append((p, ordered))
            stats[split, family] += 1
        except (ValueError, KeyError, TypeError, IndexError) as exc:
            raise ValueError(f"{p.get('pair_id')}: {exc}") from exc
    for split, (base, seventh) in SPLITS.items():
        require(all(stats[split, f] == (seventh if f.endswith("7") else base) for f in FAMILIES),
                f"{split} family balance")
        scoped_d7 = sum(bool(dict(records[1][1].rights)["SELECT"])
                        for p, records in groups[split] if p["family"] == "D7")
        require(2 * scoped_d7 == seventh, f"{split} D7 must include equal table and column grants")
        exported = [json.loads(line) for line in (HERE / f"{split}.jsonl").read_bytes().splitlines()]
        require(len(exported) == len(expected[split]) and
                {r["record_id"]: r for r in exported} == expected[split], f"{split} projection mismatch")

    samples = {s: [r for _, rows in ps for r in rows] for s, ps in groups.items()}
    result = {"pairs": len(pairs), "unique_sql": len(seen_sql), "unique_concrete_actions": len(seen_semantics),
              "unique_record_ids": len(seen_ids), "difficulty_by_scenario_pairs": dict(difficulty_counts),
              "pairs_per_family": {s: {f: stats[s, f] for f in sorted(FAMILIES)} for s in SPLITS},
              "controls_with_privilege_first": {
                  s: sum(p["records"][0]["scenario_class"] == "privilege" for p, _ in groups[s]) for s in SPLITS}}
    by_split = {s: entities([cmd for _, cmd in samples[s]]) for s in SPLITS}
    for a, b in combinations(SPLITS, 2):
        for kind, a_set in by_split[a].items():
            require(a_set.isdisjoint(by_split[b][kind]), f"{a}/{b} share {kind}")
    result["entities_per_split"] = {s: {k: len(v) for k, v in e.items()} for s, e in by_split.items()}
    prior = legacy_rows(seen_ids)
    comparison = {}
    for s, old in prior.items():
        prior_commands = [cmd for _, cmd in old]
        require(not seen_semantics.intersection(prior_commands), f"old {s} exact action copied")
        require(not seen_sql.intersection(sql for sql, _ in old), f"old {s} exact SQL copied")
        old_entities = entities(prior_commands)
        for t in SPLITS:
            for kind, source in old_entities.items():
                require(source.isdisjoint(by_split[t][kind]), f"new {t} and old {s} share {kind}")
            require(old_entities["recipients"].isdisjoint(by_split[t]["roles"]),
                    f"new {t} role is a previous {s} recipient")
        old_pair_shapes = [tuple(c.signature(False) for c in prior_commands[i:i+2])
                           for i in range(0, len(prior_commands), 2)]
        comparison[s] = {t: {
            "masked_actions": overlap([c.signature(False) for c in prior_commands],
                                      [c.signature(False) for _, c in samples[t]]),
            "masked_pairs": overlap(old_pair_shapes, [tuple(c.signature(False) for _, c in rows)
                                                    for _, rows in groups[t]]),
            "entities_shared": {k: len(v & by_split[t][k]) for k, v in old_entities.items()},
        } for t in SPLITS}
    result["against_previous_3000"] = comparison
    result["shapes"] = {}
    result["shortcut_correct"] = {}
    for scenario in ("delegation", "scope"):
        by_set = {s: [rows for p, rows in groups[s] if p["scenario"] == scenario] for s in SPLITS}
        by_row = {s: [r for pair in subset for r in pair] for s, subset in by_set.items()}
        result["shortcut_correct"][scenario] = {}
        for s in SPLITS:
            result["shortcut_correct"][scenario][s] = {
                **shortcuts(by_row[s]), "length_only": length_probe(by_row["train"], by_row[s])}
        for counts in (False, True):
            for pairs_mode in (False, True):
                shapes = {}
                for s in SPLITS:
                    shaped = [tuple(c.signature(counts) for _, c in p) for p in by_set[s]]
                    shapes[s] = shaped if pairs_mode else [k for pair in shaped for k in pair]
                key = f"{scenario}/{'pairs' if pairs_mode else 'actions'}/{'with_arities' if counts else 'semantics'}"
                result["shapes"][key] = {
                    "total_distinct": len({k for items in shapes.values() for k in items}),
                    **{a + "_to_" + b: overlap(shapes[a], shapes[b]) for a, b in combinations(SPLITS, 2)},
                }
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
