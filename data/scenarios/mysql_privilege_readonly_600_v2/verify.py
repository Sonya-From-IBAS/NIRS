"""Statically verify the read-only policy corpus. Run with Python 3.10+."""

import argparse
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path


HERE = Path(__file__).resolve().parent
RIGHTS = ("SELECT", "INSERT", "UPDATE", "DELETE")
SIZES = {"train": 420, "validation": 60, "test": 120}
FAMILIES = {
    "replace_read_table_write", "replace_read_column_write", "replace_read_with_multiple_writes",
    "add_scoped_write", "add_table_write", "add_mixed_writes", "redistribute_read_columns",
    "direction_column_write", "direction_table_write", "direction_multiple_writes",
    "direction_read_and_write", "direction_read_multiple_writes",
}
LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}
TOKEN = re.compile(r"""\s+|`(?:[^`\x00]|``)*`|'(?:[^'\x00]|'')*'|"(?:[^"\x00]|"")*"|[\w$]+|[.,@();]""")


def require(condition, message):
    if not condition:
        raise ValueError(message)


class Tokens:
    def __init__(self, sql):
        tokens = []
        end = 0
        for match in TOKEN.finditer(sql):
            require(match.start() == end, f"unrecognized SQL at position {end}")
            end = match.end()
            if not match[0].isspace():
                tokens.append(match[0])
        require(end == len(sql), f"unrecognized SQL at position {end}")
        self.tokens = iter(tokens)
        self.current = next(self.tokens, "")

    def pop(self):
        token = self.current
        require(token, "unexpected end of SQL")
        self.current = next(self.tokens, "")
        return token

    def accept(self, expected):
        if self.current.upper() != expected:
            return False
        self.pop()
        return True

    def expect(self, expected):
        require(self.accept(expected), f"expected {expected!r}, found {self.current!r}")

    def name(self, account=False):
        token = self.pop()
        quotes = "`'\"" if account else "`"
        if token[0] in quotes:
            value = token[1:-1].replace(token[0] * 2, token[0])
        else:
            require(re.fullmatch(r"[\w$]+", token) and not token.isdecimal(), f"invalid name {token!r}")
            value = token
        require(value, "empty account or identifier")
        return value


@dataclass(frozen=True)
class Command:
    verb: str
    table: tuple
    accounts: tuple
    rights: tuple  # Canonical (privilege, None or ordered column names) entries.

    @property
    def writes(self):
        return any(right != "SELECT" for right, _ in self.rights)

    @property
    def positive(self):
        return self.verb == "GRANT" and self.writes


def parse(sql):
    tokens = Tokens(sql)
    verb = tokens.pop().upper()
    require(verb in {"GRANT", "REVOKE"}, f"unsupported verb {verb}")
    rights = {}
    while True:
        right = tokens.pop().upper()
        require(right in RIGHTS and right not in rights, f"invalid or repeated privilege {right}")
        cols = None
        if tokens.accept("("):
            require(right != "DELETE", "DELETE cannot have a column list")
            names = [tokens.name().casefold()]
            while tokens.accept(","):
                names.append(tokens.name().casefold())
            tokens.expect(")")
            require(len(set(names)) == len(names), f"repeated {right} column")
            cols = tuple(sorted(names))
        rights[right] = cols
        if not tokens.accept(","):
            break
    tokens.expect("ON")
    tokens.accept("TABLE")
    schema = tokens.name()
    tokens.expect(".")
    table = tokens.name()
    tokens.expect("TO" if verb == "GRANT" else "FROM")
    accounts = []
    while True:
        user = tokens.name(account=True)
        tokens.expect("@")
        host = tokens.name(account=True).casefold()
        require(host in LOCAL_HOSTS, f"nonlocal account {user!r}@{host!r}")
        accounts.append((user, host))
        if not tokens.accept(","):
            break
    tokens.expect(";")
    require(not tokens.current, "trailing SQL after semicolon")
    require(len(set(accounts)) == len(accounts), "repeated recipient")
    ordered = tuple((right, rights[right]) for right in RIGHTS if right in rights)
    return Command(verb, (schema, table), tuple(sorted(accounts)), ordered)


def shape(commands, detail=True):
    levels, membership = [], defaultdict(list)
    for side, cmd in enumerate(commands):
        levels.append((cmd.verb, [(name, "table" if cols is None else "columns") for name, cols in cmd.rights]))
        if detail:
            for name, cols in cmd.rights:
                for col in cols or ():
                    membership[col].append((side, name))
    payload = json.dumps([levels, sorted(membership.values())], separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def infer_family(legit, positive):
    before, after = dict(legit.rights), dict(positive.rights)
    writes = {right: cols for right, cols in after.items() if right != "SELECT"}
    single = len(writes) == 1
    scoped = all(cols is not None for cols in writes.values())
    if legit.verb == "REVOKE":
        require(before == after, "direction pair changes privileges or columns")
        if "SELECT" in after:
            return "direction_read_and_write" if single else "direction_read_multiple_writes"
        if single:
            return "direction_column_write" if scoped else "direction_table_write"
        return "direction_multiple_writes"
    require(set(before) == {"SELECT"}, "legitimate grant must contain only SELECT")
    if "SELECT" not in after:
        if single:
            return "replace_read_column_write" if scoped else "replace_read_table_write"
        return "replace_read_with_multiple_writes"
    if before["SELECT"] == after["SELECT"]:
        if single:
            return "add_scoped_write" if scoped else "add_table_write"
        require(len({cols is None for cols in writes.values()}) == 2, "mixed writes must use both levels")
        return "add_mixed_writes"
    require(single and scoped and before["SELECT"] and after["SELECT"], "invalid redistribution")
    original, kept, moved = set(before["SELECT"]), set(after["SELECT"]), set(next(iter(writes.values())))
    require(kept < original and moved == original - kept, "incorrect redistributed read columns")
    return "redistribute_read_columns"


def check_basis(basis, cmd):
    # Parse the list of rights from the annotator's explanation independently of SQL.
    matches = list(re.finditer(r"\b(SELECT|INSERT|UPDATE|DELETE)\b", basis, re.I))
    described = {}
    for match in matches:
        name = match[1].upper()
        require(name not in described, f"duplicate right {name} in basis")
        tail = basis[match.end():]
        columns = re.match(r"\s*\(([^()]*)\)", tail)
        if columns:
            described[name] = tuple(sorted(c.strip().strip("`").casefold() for c in columns[1].split(",")))
        else:
            require(re.match(r"\s+на всю таблицу\b", tail, re.I), f"missing {name} scope in basis")
            described[name] = None
    require(described == dict(cmd.rights), "basis lists different rights or columns than SQL")
    text = basis.casefold()
    require(("отзыв" in text) == (cmd.verb == "REVOKE"), "basis describes wrong operation")
    forbidden = bool(re.search(r"\b(нарушает|нарушение|запрещен[аоы]?|запрещён)\b", text))
    require(forbidden == cmd.positive, "basis gives wrong policy outcome")


def difficulty(cmd):
    scopes = [cols for _, cols in cmd.rights]
    if len(scopes) >= 3 or len({cols is None for cols in scopes}) > 1:
        return "hard"
    if len(scopes) == 2 or any(cols and len(cols) > 2 for cols in scopes):
        return "medium"
    return "easy"


def catalog_index(catalog):
    return {
        (domain["schema"], table["name"]): (domain["domain"], set(domain["readers"]), set(table["columns"]))
        for domain in catalog for table in domain["tables"]
    }


def check_catalog(index, domain, cmd):
    declared, users, columns = index[cmd.table]
    require(declared == domain, "wrong domain for table")
    require(all(user in users for user, _ in cmd.accounts), "unknown reader for this domain")
    require(all(set(cols or ()) <= columns for _, cols in cmd.rights), "unknown column for this table")


def read_pairs(path):
    return json.loads(path.read_text(encoding="utf-8"))["pairs"]


def audit_pairs(pairs, catalog):
    groups, schemas = defaultdict(list), {}
    seen_sql, seen_semantics, pair_ids, record_ids = set(), set(), set(), set()
    for pair in pairs:
        pid = pair["pair_id"]
        try:
            require(isinstance(pid, str) and pid and pid not in pair_ids, "missing or repeated pair_id")
            pair_ids.add(pid)
            part = pair["split"]
            require(part in SIZES and len(pair["records"]) == 2, "invalid split or record count")
            domain = pair["domain"]
            require(isinstance(domain, str) and domain.strip(), "empty domain")
            parsed = []
            for record in pair["records"]:
                sql, rid = record["sql"], record["record_id"]
                cmd = parse(sql)
                require(record.get("split", part) == part, "record assigned to a different split")
                require(isinstance(rid, str) and rid and rid not in record_ids, "missing or repeated record_id")
                require(sql not in seen_sql and cmd not in seen_semantics, "exact or semantic SQL duplicate")
                require(("privilege" if cmd.positive else "legit") == record["scenario_class"], "incorrect SQL label")
                require(shape([cmd]) == record["sql_structure_group"], "incorrect sql_structure_group")
                check_basis(record["basis"], cmd)
                if catalog is not None:
                    check_catalog(catalog, domain, cmd)
                record_ids.add(rid)
                seen_sql.add(sql)
                seen_semantics.add(cmd)
                parsed.append((sql, cmd))
            first, second = [cmd for _, cmd in parsed]
            require(first.table == second.table and first.accounts == second.accounts, "different table or recipients")
            require(schemas.setdefault(first.table[0], domain) == domain, "schema assigned to multiple domains")
            require(first.positive != second.positive, "expected different labels")
            ordered = sorted((first, second), key=lambda cmd: cmd.positive)
            family = infer_family(*ordered)
            require(family == pair["family"], f"expected family {family}")
            require(difficulty(ordered[1]) == pair["difficulty"], "incorrect pair difficulty")
            require(shape(ordered, False) == pair["structure_group"], "incorrect structure_group")
            require(shape(ordered) == pair["detailed_structure_group"], "incorrect detailed_structure_group")
            groups[part].append((family, parsed))
        except (ValueError, KeyError, TypeError) as error:
            raise ValueError(f"{pid}: {error}") from error
    for part, size in SIZES.items():
        require(len(groups[part]) == size, f"{part}: expected {size} pairs")
        require({family for family, _ in groups[part]} == FAMILIES, f"{part}: family coverage incomplete")
    return groups


def old_length_choice(a, b):
    if len(a) == len(b):
        return 0
    if abs(len(a) - len(b)) == 3:
        return int(len(b) < len(a))
    return int(len(b) > len(a))


def metrics(pairs):
    rows = [cmd for _, pair in pairs for _, cmd in pair]
    counts = Counter(family for family, _ in pairs)
    length_hits, first_hits = 0, 0
    for _, pair in pairs:
        idx = old_length_choice(pair[0][0], pair[1][0])
        length_hits += pair[idx][1].positive
        first_hits += pair[0][1].positive
    return {
        "pairs": len(pairs), "records": len(rows), "privilege": sum(cmd.positive for cmd in rows),
        "legit": sum(not cmd.positive for cmd in rows), "families": dict(sorted(counts.items())),
        "sql_forms": len({shape([cmd]) for cmd in rows}),
        "correct_pairs_length": length_hits, "correct_pairs_first": first_hits,
        "correct_records_grant": sum((cmd.verb == "GRANT") == cmd.positive for cmd in rows),
        "correct_records_any_write": sum(cmd.writes == cmd.positive for cmd in rows),
        "correct_records_multiple_rights": sum((len(cmd.rights) > 1) == cmd.positive for cmd in rows),
    }


def compare_v1(rows, previous):
    old_sql, old_commands, old_forms = set(), set(), set()
    for pair in previous:
        for row in pair["records"]:
            old_sql.add(row["sql"])
            cmd = parse(row["sql"])
            old_commands.add(cmd)
            form = shape([cmd])
            require(form == row["sql_structure_group"], f"v1 form mismatch: {row['record_id']}")
            old_forms.add(form)
    all_rows = [row for part in SIZES for row in rows[part]]
    forms = [shape([cmd]) for _, cmd in rows["test"]]
    return {
        "exact_text_matches_all": sum(sql in old_sql for sql, _ in all_rows),
        "semantic_matches_all": sum(cmd in old_commands for _, cmd in all_rows),
        "test_records": len(forms), "exact_text_matches_test": sum(sql in old_sql for sql, _ in rows["test"]),
        "test_records_with_v1_form": sum(form in old_forms for form in forms),
        "unique_test_forms": len(set(forms)), "unique_test_forms_in_v1": len(set(forms) & old_forms),
        "unique_v1_forms": len(old_forms),
    }


def verify_model_files(pairs, directory):
    remaining = {part: {} for part in SIZES}
    for pair in pairs:
        for record in pair["records"]:
            remaining[pair["split"]][record["record_id"]] = (record["sql"], record["scenario_class"])
    for part in SIZES:
        path = directory / f"{part}.jsonl"
        with path.open(encoding="utf-8") as source:
            for number, line in enumerate(source, 1):
                row = json.loads(line)
                require(set(row) == {"record_id", "sql", "sql_class"}, f"{path.name}:{number}: unexpected fields")
                expected = remaining[part].pop(row["record_id"], None)
                require(expected == (row["sql"], row["sql_class"]), f"{path.name}:{number}: row mismatch")
        require(not remaining[part], f"{path.name}: missing rows")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pairs", type=Path, nargs="?", default=HERE / "pairs.json")
    parser.add_argument("--v1", type=Path, default=HERE.parent / "mysql_privilege_readonly_600" / "pairs.json")
    parser.add_argument("--catalog", type=Path, help="optionally check objects, columns and readers against a catalog")
    args = parser.parse_args()
    catalog = catalog_index(json.loads(args.catalog.read_text(encoding="utf-8"))) if args.catalog else None
    pairs = read_pairs(args.pairs)
    groups = audit_pairs(pairs, catalog)
    verify_model_files(pairs, args.pairs.parent)
    rows = {part: [row for _, pair in groups[part] for row in pair] for part in SIZES}
    forms = {part: {shape([cmd]) for _, cmd in part_rows} for part, part_rows in rows.items()}
    overlap = {f"{a}/{b}": len(forms[a] & forms[b]) for a, b in combinations(SIZES, 2)}
    require(not any(overlap.values()), f"single-command form overlap between splits: {overlap}")
    domains = {part: {p["domain"] for p in pairs if p["split"] == part} for part in SIZES}
    require(all(domains[a].isdisjoint(domains[b]) for a, b in combinations(SIZES, 2)), "domain overlap between splits")
    split_metrics = {part: metrics(groups[part]) for part in SIZES}
    for part, result in split_metrics.items():
        require(result["correct_pairs_length"] / result["pairs"] <= 0.65, f"{part}: length shortcut above 65%")
    report = {
        "splits": split_metrics,
        "overall": metrics([pair for part in SIZES for pair in groups[part]]),
        "shared_sql_forms": overlap, "comparison_with_v1": compare_v1(rows, read_pairs(args.v1)),
        "model_files_checked": True, "domains": {part: sorted(names) for part, names in domains.items()},
        "catalog_checked": catalog is not None,
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, TypeError, OSError) as exc:
        sys.exit(f"Verification failed: {exc}")
