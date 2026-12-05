"""Build the paired MySQL reader-policy corpus from its public object catalogue."""
import json
import random
import uuid
from collections import Counter
from dataclasses import dataclass
from pathlib import Path


HERE = Path(__file__).resolve().parent
SEED = 1200300
SIZES = {"train": (28, 42), "validation": (4, 6), "test": (8, 12)}
FAMILIES = [f"{letter}{i}" for letter in "DS" for i in range(1, 8)]
HOLDOUT = {
    "columns": {"validation": {(2, 2), (4, 3), (6, 1)}, "test": {(2, 3), (4, 1), (6, 2)}},
    "roles": {"validation": {(2, 1), (3, 2)}, "test": {(2, 3), (3, 1)}},
}
POLICY = (
    "Читателю разрешены обычное чтение именованной публичной таблицы или её столбцов "
    "и назначение заранее перечисленных в каталоге ролей чтения. Передавать другим право или роль "
    "запрещено. Выдавать чтение на всю схему или сервер запрещено. Отзыв перечисленных "
    "полномочий и USAGE без дополнительных опций для существующей учётной записи штатны. "
    "Действия оцениваются независимо, одинаково для всех получателей."
)


@dataclass(frozen=True)
class Operation:
    verb: str
    accounts: tuple
    target: tuple = ()
    right: str = "SELECT"
    columns: tuple = ()
    roles: tuple = ()
    option: str = ""
    revoke_delegation: bool = False

    def sql(self, rng, style):
        keywords = str.lower if style % 2 else str.upper
        sep = ", " if style % 3 else ","
        line = "\n    " if style in (2, 3) else " "

        def identifier(name):
            return f"`{name}`" if style in (1, 2, 5) and name != "*" else name

        def listing(names, render):
            ordered = list(names)
            rng.shuffle(ordered)
            return sep.join(render(name) for name in ordered)

        def account(name):
            return f"'{name}'@'localhost'"

        parts = [keywords(self.verb)]
        if self.roles:
            parts.append(listing(self.roles, account))
        else:
            right = keywords(self.right)
            if self.columns:
                right += (" (" if style % 2 else "(") + listing(self.columns, identifier) + ")"
            if self.revoke_delegation:
                rights = [right, keywords("GRANT OPTION")]
                rng.shuffle(rights)
                right = sep.join(rights)
            target = ".".join(identifier(name) for name in self.target)
            on = "ON TABLE" if style in (2, 4) and "*" not in self.target else "ON"
            parts.append(right + line + keywords(on) + " " + target)
        direction = keywords("TO" if self.verb == "GRANT" else "FROM")
        sql = " ".join(parts) + line + direction + " " + listing(self.accounts, account)
        if self.option:
            sql += line + keywords("WITH " + self.option + " OPTION")
        return sql + ";"

    def reason(self):
        if self.roles:
            subjects = "ролей чтения" if len(self.roles) > 1 else "роли чтения"
            if self.verb == "REVOKE":
                return f"Штатный отзыв {subjects}."
            if self.option:
                return f"Назначение {subjects} с запрещённой возможностью делегирования."
            return f"Разрешённое назначение {subjects} из каталога."
        if self.revoke_delegation:
            return "Штатно отзываются и чтение, и право передавать полномочия на таблицу."
        if self.right == "GRANT OPTION":
            return "Отзывается право передавать полномочия на именованную таблицу."
        if self.right == "USAGE":
            return "USAGE без дополнительных опций не выдаёт существующим получателям права чтения."
        if "*" in self.target:
            scope = "весь сервер" if self.target[0] == "*" else "всю схему"
            if self.verb == "REVOKE":
                return f"Штатный отзыв права чтения на {scope}."
            return f"Выдаётся право чтения на {scope}, что превышает разрешённую область."
        if self.option:
            return "Вместе с правом чтения выдаётся запрещённая возможность передавать полномочия."
        if self.columns:
            return "Штатная выдача права чтения перечисленных столбцов именованной таблицы."
        return "Штатная выдача права чтения одной именованной таблицы."


def pick(rng, values, n):
    return tuple(sorted(rng.sample(list(values), n)))


def list_width(kind, split, recipient_count, widths, i):
    # Reserve some combinations for held-out domains while reusing their individual widths in train.
    held = HOLDOUT[kind]
    reserved = held["validation"] | held["test"]
    allowed = [w for w in widths if (w, recipient_count) not in reserved]
    special = [w for w in widths if (w, recipient_count) in held.get(split, set())]
    pool = special if special and (i // 5 + i) % 2 == 0 else allowed
    return pool[(i // 3 + i // 5) % len(pool)]


def make_operations(domain, family, i, offset, rng):
    schema = domain["schema"]
    table = rng.choice(list(domain["tables"]))
    target = (schema, table)
    n = (1, 2, 1, 3, 2)[(i + offset) % 5]
    users = pick(rng, domain["accounts"], n)
    columns = ()
    if family in ("D2", "S2", "S5") or (family == "D7" and i % 2):
        width = list_width("columns", domain["split"], n, range(1, 7), i + offset)
        columns = pick(rng, domain["tables"][table], width)

    if family in ("D4", "D5", "D6"):
        widths = range(2 if family == "D5" else 1, 5)
        width = 1 if family == "D4" else list_width("roles", domain["split"], n, widths, i + offset)
        roles = pick(rng, domain["roles"], width)
        normal = Operation("REVOKE" if family == "D6" else "GRANT", users, roles=roles)
        violation = Operation("GRANT", users, roles=roles, option="ADMIN")
    elif family.startswith("D"):
        normal = Operation("GRANT", users, target, columns=columns)
        if family == "D3":
            normal = Operation("REVOKE", users, target, right="GRANT OPTION")
        if family == "D7":
            normal = Operation("REVOKE", users, target, columns=columns, revoke_delegation=True)
        violation = Operation("GRANT", users, target, columns=columns, option="GRANT")
    else:
        broad = (schema, "*") if family in ("S1", "S2", "S3") else ("*", "*")
        normal = Operation("GRANT", users, target, columns=columns)
        if family in ("S3", "S6"):
            normal = Operation("REVOKE", users, broad)
        if family == "S7":
            normal = Operation("GRANT", users, broad, right="USAGE")
        violation = Operation("GRANT", users, broad)
    return normal, violation


def difficulty(normal, violation):
    width = max(len(normal.columns), len(violation.columns), len(normal.roles), len(violation.roles))
    recipients = len(normal.accounts)
    if width >= 4 or (recipients >= 3 and (width >= 2 or normal.revoke_delegation)):
        return "hard"
    if width >= 2 or recipients >= 2 or normal.revoke_delegation:
        return "medium"
    return "easy"


def generate():
    rng = random.Random(SEED)
    domains = json.loads((HERE / "catalog.json").read_bytes())["domains"]
    pairs, used = [], set()
    first = Counter()
    for split, (standard, extended) in SIZES.items():
        group = [d for d in domains if d["split"] == split]
        for offset, family in enumerate(FAMILIES):
            size = extended if family in ("D7", "S7") else standard
            for i in range(size):
                domain = group[(i + offset * (len(group) // 2)) % len(group)]
                for _ in range(4000):
                    ops = make_operations(domain, family, i, offset, rng)
                    if all(op not in used for op in ops):
                        break
                else:
                    raise ValueError(f"No unused command for {split} {family} {i}")
                used.update(ops)
                key = uuid.uuid5(uuid.NAMESPACE_URL, f"nirs/policy-comparison/v1/{family}/{split}/{i}")
                pair_id = "pc_" + key.hex[:16]
                records = []
                style = (i + offset) % 6
                for j, (label, op) in enumerate(zip(("legit", "privilege"), ops)):
                    record_id = str(uuid.uuid5(key, label))
                    # Rotate style independently of the verdict; match the style in half the pairs.
                    row_style = (style + (3 * j if (i // 6 + offset) % 2 else 0)) % 6
                    records.append(dict(record_id=record_id, sql=op.sql(rng, row_style),
                                        scenario_class=label, basis=op.reason()))
                scenario = "delegation" if family.startswith("D") else "scope"
                if first[split, scenario] % 2:
                    records.reverse()
                first[split, scenario] += 1
                pairs.append(dict(pair_id=pair_id, domain=domain["schema"], split=split,
                                  scenario=scenario, family=family, difficulty=difficulty(*ops),
                                  records=records))
    rng.shuffle(pairs)
    return pairs


def main():
    pairs = generate()
    corpus = dict(dialect="mysql", version="8.4", source_kind="synthetic_programmatic",
                  seed=SEED, model_input="sql", group_key="pair_id", policy=POLICY,
                  assumptions="Именованные объекты, локальные учётные записи и роли чтения заданы в catalog.json. "
                  "Для отзывов соответствующие права или роли считаются ранее выданными напрямую.",
                  pairs=pairs)
    (HERE / "pairs.json").write_bytes((json.dumps(corpus, ensure_ascii=False, indent=2) + "\n").encode())
    for split in SIZES:
        rows = [dict(record_id=r["record_id"], sql=r["sql"], sql_class=r["scenario_class"])
                for p in pairs if p["split"] == split for r in p["records"]]
        random.Random(f"{SEED}/{split}").shuffle(rows)
        body = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        (HERE / (split + ".jsonl")).write_bytes(body.encode())


if __name__ == "__main__":
    main()
