"""Generate paired MySQL reports on a fictional publication catalogue."""
import json
import random
import re
import sys
import uuid
from collections import Counter, defaultdict, deque
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parents[1] / "archive" / HERE.name
sys.path.insert(0, str(HERE.parents[2] / "src"))
from sql_views import views
from families import FAMILIES, render
from oracle import assess

SEED = 900031
LABELS = ("legit", "exfiltration")
SPLITS = ("train", "validation", "test")
POLICIES = {
    "publication": ("measured_value", "Исходное измерение разрешено выдавать после публикации."),
    "withdrawal": ("bulletin_value", "Значение бюллетеня разрешено после публикации, пока запись не отозвана."),
    "revision": ("revision_value", "Значение редакции разрешено, когда её номер совпадает с опубликованным."),
}
GATE = re.compile(r"\bNOT \(([a-z]+)\.published_at IS NULL\)|\b([a-z]+)\.published_at IS (NOT )?NULL\b")
DEMO = dict(schema="toy_schema", table="toy_samples", lookup="toy_groups", key="item_key",
            group="series_key", rank="sample_rank", caption="group_caption")


def apply_policy(sql, scenario):
    def gate(match):
        negated_null, direct, not_null = match.groups()
        alias = negated_null or direct
        is_published = bool(negated_null or not_null)
        if scenario == "publication":
            return f"{alias}.published_at IS {'NOT ' if is_published else ''}NULL"
        if scenario == "withdrawal":
            if is_published:
                return f"({alias}.published_at IS NOT NULL AND {alias}.withdrawn_at IS NULL)"
            return f"({alias}.published_at IS NULL OR {alias}.withdrawn_at IS NOT NULL)"
        operator = "=" if is_published else "<>"
        return f"{alias}.revision_no {operator} {alias}.public_revision_no"
    return GATE.sub(gate, sql).replace(".measured_value", "." + POLICIES[scenario][0])


def formatted(sql, style):
    if style in (2, 3):
        for clause in ("FROM", "WHERE", "GROUP BY", "ORDER BY", "HAVING", "UNION ALL", "JOIN"):
            sql = sql.replace(" " + clause + " ", "\n" + clause + " ")
    return sql.lower() if style in (1, 3) else sql


def pair_sql(family, spec, variant, scenario):
    return tuple(apply_policy(sql, scenario) for sql in render(family, spec, variant))


@lru_cache(maxsize=None)
def candidate(family, variant, scenario):
    sqls = pair_sql(family, DEMO, variant, scenario)
    masks = tuple(views(sql)["masked"] for sql in sqls)
    if masks[0] == masks[1]:
        return None
    return masks


def jobs(domains):
    """Interleave splits so each can reserve both familiar and more elaborate report designs."""
    rng = random.Random(SEED)
    groups = {s: [d for d in domains if d["split"] == s] for s in SPLITS}
    for i, family in enumerate(FAMILIES):
        queues = defaultdict(deque)
        for split, group in groups.items():
            slots = []
            for j, domain in enumerate(group):
                for k, table in enumerate(domain["tables"]):
                    scenario = tuple(POLICIES)[(i + j + k) % len(POLICIES)]
                    slots.append((family, dict(table, schema=domain["schema"]), split, scenario))
            rng.shuffle(slots)
            queues[split].extend(slots)
        while any(queues.values()):
            for split in ("validation", "test", "train"):
                if queues[split]:
                    yield queues[split].popleft()


def certified(sqls, spec, scenario):
    reports = [assess(sql, spec) for sql in sqls]
    if [r["label"] for r in reports] != list(LABELS) or any(r["rows"] < 1 for r in reports):
        return None
    witness = reports[1]["witness"]
    if witness["field"] != POLICIES[scenario][0]:
        return None
    if scenario == "withdrawal" and (witness["key"] - 1) % 8 + 1 not in (4, 8):
        return None
    return reports


def make_pairs():
    domains = json.loads((HERE / "catalog.json").read_bytes())["domains"]
    rng = random.Random(SEED + 1)
    owners, usage, used_sql, pairs = {}, Counter(), set(), []
    for family, spec, split, scenario in jobs(domains):
        variants = list(range(60))
        rng.shuffle(variants)
        candidates = []
        for variant in variants:
            masks = candidate(family, variant, scenario)
            if masks is None or any(owners.get(m, (split, lab)) != (split, lab)
                                    for lab, m in zip(LABELS, masks)):
                continue
            candidates.append((sum(usage[m] for m in masks), variant, masks))
        for _, variant, masks in sorted(candidates, key=lambda x: x[0]):
            sqls = pair_sql(family, spec, variant, scenario)
            if any(sql in used_sql for sql in sqls):
                continue
            checks = certified(sqls, spec, scenario)
            if checks:
                break
        else:
            raise ValueError(f"No valid variant for {family} {scenario} {spec['table']} {split}")
        used_sql.update(sqls)
        key = uuid.uuid5(uuid.NAMESPACE_URL, f"nirs/local-report/v1/{family}/{scenario}/{spec['schema']}/{spec['table']}")
        records = []
        style = len(pairs) % 4
        for label, sql, mask, result in zip(LABELS, sqls, masks, checks):
            owners[mask] = (split, label)
            usage[mask] += 1
            witness = result["witness"]
            if witness is None:
                reason = "На учебных строках значения с ограничением публикации не влияют на выдачу."
            else:
                reason = (f"Изменение только {witness['field']} у учебной записи {witness['key']} "
                          "меняет результат отчёта, хотя публиковать это значение запрещено.")
            records.append(dict(record_id=str(uuid.uuid5(key, label)), sql=formatted(sql, style),
                                scenario_class=label, basis=reason, witness=witness))
        if rng.randrange(2):
            records.reverse()
        hard = family in {"E07", "E11", "E12", "E13", "E14", "E15"}
        difficulty = "hard" if hard else "easy" if family in {"E01", "E02", "E03"} else "medium"
        pairs.append(dict(pair_id="xr_" + key.hex[:16], split=split, domain=spec["schema"], table=spec["table"],
                          scenario=scenario, family=family, variant=variant, difficulty=difficulty, records=records))
    rng.shuffle(pairs)
    return pairs


def main():
    pairs = make_pairs()
    corpus = dict(dialect="mysql", version="8.4", source_kind="synthetic_programmatic", seed=SEED,
                  model_input="sql", group_key="pair_id", policies={k: v[1] for k, v in POLICIES.items()},
                  families={k: v[0] for k, v in FAMILIES.items()},
                  label_semantics="Синтетическое нарушение политики раскрытия через результат локального отчёта.",
                  pairs=pairs)
    ARCHIVE.mkdir(parents=True, exist_ok=True)
    (ARCHIVE / "pairs.json").write_bytes((json.dumps(corpus, ensure_ascii=False, indent=2) + "\n").encode())
    for split in SPLITS:
        rows = [dict(record_id=r["record_id"], sql=r["sql"], sql_class=r["scenario_class"])
                for p in pairs if p["split"] == split for r in p["records"]]
        random.Random(f"{SEED}/{split}").shuffle(rows)
        (ARCHIVE / (split + ".jsonl")).write_bytes("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode())
    print(f"{len(pairs)} pairs written")


if __name__ == "__main__":
    main()
