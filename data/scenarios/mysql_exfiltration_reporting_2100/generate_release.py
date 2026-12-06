"""Rebuild paired local public reports with nullable policy fields and held-out report families."""
import json
import random
import re
import sys
import uuid
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
OLD = HERE.with_name("mysql_exfiltration_reporting_900")
ARCHIVE = OLD.parents[1] / "archive" / OLD.name
sys.path.insert(0, str(OLD))
sys.path.insert(0, str(HERE.parents[2] / "src"))
import families as original_forms
from oracle import assess
from sql_views import Symbols, lex, masked_tokens
import report_forms

SEED = 210061
POLICIES = {
    "publication": ("measured_value", "Разрешены измерения из опубликованных записей."),
    "withdrawal": ("bulletin_value", "Бюллетень должен быть опубликован и действовать на момент выдачи."),
    "revision": ("revision_value", "Оба номера редакции должны быть известны и совпадать."),
    "consent": ("consent_value", "Для включения в публичную выдачу требуется явное согласие со значением 1."),
    "embargo": ("embargo_value", "Публичная выдача разрешена с указанного дня. Обе даты должны быть известны."),
    "minimum_group": ("summary_value", "Публикация сводного значения разрешена, когда известная численность достигает установленного порога."),
}
SPLIT_QUOTAS = {"train": 245, "validation": 35, "test": 70}  # pairs per policy
NEW_FORMS = {"train": range(16, 25), "validation": range(25, 28), "test": range(28, 31)}
FORM_NAMES = {**original_forms.FAMILIES, **report_forms.FAMILIES}
FIELD_NAMES = {
    "measured_value": ("reading", "observed_level", "sample_result", "measurement"),
    "bulletin_value": ("issue_total", "listed_value", "announced_level", "bulletin_amount"),
    "revision_value": ("version_amount", "edition_result", "revised_level", "edition_reading"),
    "consent_value": ("shareable_result", "participant_reading", "submitted_value", "sample_amount"),
    "embargo_value": ("scheduled_result", "planned_level", "scheduled_amount", "release_reading"),
    "summary_value": ("group_score", "series_estimate", "summary_level", "cohort_result"),
    "published_at": ("release_stamp", "issued_at", "publication_day", "announced_on"),
    "withdrawn_at": ("recall_stamp", "revoked_at", "withdrawal_day", "cancelled_on"),
    "revision_no": ("draft_version", "edition_no", "current_issue", "working_revision"),
    "public_revision_no": ("approved_version", "public_edition", "released_issue", "accepted_revision"),
    "share_allowed": ("sharing_choice", "consent_flag", "sharing_approved", "publication_consent"),
    "release_day": ("release_from", "opening_day", "available_on", "scheduled_day"),
    "report_day": ("as_of_day", "reporting_day", "catalog_day", "snapshot_day"),
    "sample_count": ("series_size", "sample_size", "group_count", "observed_count"),
    "minimum_count": ("min_series_size", "release_floor", "min_group_count", "sample_floor"),
}
GATE = re.compile(r"\bNOT \(([a-z]+)\.published_at IS NULL\)|\b([a-z]+)\.published_at IS (NOT )?NULL\b", re.I)
FIELD = re.compile(r"(?<=\.)([a-z][a-z0-9_]*)", re.I)


def load_json(path):
    return json.loads(path.read_bytes())


def write_json(path, data):
    path.write_bytes((json.dumps(data, ensure_ascii=False, indent=2) + "\n").encode())


def schema_catalog():
    domains = load_json(OLD / "catalog.json")["domains"]
    rng = random.Random(SEED)
    for domain in domains:
        for table in domain["tables"]:
            topic = table["table"].split("_")[0]
            table["fields"] = {key: topic + "_" + rng.choice(names) for key, names in FIELD_NAMES.items()}
    return domains


def gate(alias, policy, allowed, style):
    def c(key):
        return f"{alias}.{key}"

    def null(key, missing):
        test = "IS NULL" if missing else "IS NOT NULL"
        if style % 2:
            opposite = "IS NOT NULL" if missing else "IS NULL"
            return f"NOT ({c(key)} {opposite})"
        return f"{c(key)} {test}"

    def combine(terms, op):
        if style % 4 >= 2:
            terms = terms[::-1]
        return "(" + f" {op} ".join(f"({t})" for t in terms) + ")"

    if policy == "publication":
        return null("published_at", not allowed)
    if policy == "withdrawal":
        return combine([null("published_at", not allowed), null("withdrawn_at", allowed)], "AND" if allowed else "OR")
    if policy == "consent":
        left, right, op, inverse = "share_allowed", None, "=", "<>"
    else:
        left, right, op, inverse = {
            "revision": ("revision_no", "public_revision_no", "=", "<>"),
            "embargo": ("release_day", "report_day", "<=", ">"),
            "minimum_group": ("sample_count", "minimum_count", ">=", "<"),
        }[policy]
    fields = [left, right] if right else [left]
    # Both predicates are total for nullable inputs, including the negative CASE guard.
    # Distribute positive form, negated complement and operand order across both labels.
    positive = allowed if style % 8 < 4 else not allowed
    symbol = op if positive else inverse
    a, b = c(left), c(right) if right else "1"
    if style % 3 == 1:
        a, b = b, a
        symbol = {"=": "=", "<>": "<>", "<=": ">=", ">=": "<=", ">": "<", "<": ">"}[symbol]
    terms = [null(key, not positive) for key in fields] + [f"{a} {symbol} {b}"]
    condition = combine(terms, "AND" if positive else "OR")
    return condition if allowed == positive else f"NOT ({condition})"


def compile_sql(sql, spec, policy, style):
    def replace(match):
        negative_test, direct, not_null = match.groups()
        return gate(negative_test or direct, policy, bool(negative_test or not_null), style)
    sql = GATE.sub(replace, sql).replace(".measured_value", "." + POLICIES[policy][0])
    return FIELD.sub(lambda m: spec["fields"].get(m[0], m[0]), sql)


def signature(sql):
    return " ".join(masked_tokens(lex(sql), Symbols()))


def jobs(domains):
    historic = ARCHIVE / "pairs.json"
    old_pairs = load_json(historic if historic.exists() else OLD / "pairs.json")["pairs"]
    bad = {r["pair_id"] for r in load_json(OLD / "eda_metrics.json")["missing_public_revision"]["affected"]}
    if len(bad) != 110 or not bad <= {p["pair_id"] for p in old_pairs}:
        raise ValueError("Historical exclusion list is incomplete")
    by_table = {(d["schema"], t["table"]): dict(t, schema=d["schema"]) for d in domains for t in d["tables"]}
    grouped = {s: [by_table[d["schema"], t["table"]] for d in domains if d["split"] == s for t in d["tables"]]
               for s in SPLIT_QUOTAS}
    existing = Counter()
    rng = random.Random(SEED)
    for p in old_pairs:
        if p["pair_id"] in bad:
            continue
        existing[p["split"], p["scenario"]] += 1
        ids = {r["scenario_class"]: r["record_id"] for r in p["records"]}
        yield (p["pair_id"], ids, by_table[p["domain"], p["table"]], p["split"], p["scenario"],
               p["family"], p["variant"], "revised_previous_pair")
    for split, quota in SPLIT_QUOTAS.items():
        for pi, policy in enumerate(POLICIES):
            family_ids = list(NEW_FORMS[split])
            tables = list(grouped[split])
            rng.shuffle(tables)
            for i in range(quota - existing[split, policy]):
                family = f"E{family_ids[(i + pi) % len(family_ids)]:02}"
                spec = tables[i % len(tables)]
                key = uuid.uuid5(uuid.NAMESPACE_URL, f"nirs/reports/v2/{split}/{policy}/{i}")
                ids = {k: str(uuid.uuid5(key, k)) for k in ("legit", "exfiltration")}
                yield "xr2_" + key.hex, ids, spec, split, policy, family, rng.randrange(60), "new"


def main():
    domains = schema_catalog()
    rng = random.Random(SEED + 1)
    owners, used_sql, pairs = {}, set(), []
    for pid, ids, spec, split, policy, family, first_variant, origin in jobs(domains):
        renderer = original_forms.render if family in original_forms.FAMILIES else report_forms.render
        start = rng.randrange(24)
        for attempt in range(120):
            variant = first_variant if attempt < 12 else (first_variant + attempt // 4) % 60
            style = (start + attempt) % 24
            raw = renderer(family, spec, variant)
            sqls = [compile_sql(sql, spec, policy, style) for sql in raw]
            sigs = [signature(sql) for sql in sqls]
            if sigs[0] == sigs[1] or any(s in used_sql for s in sqls):
                continue
            if any(s in owners and owners[s] != (split, lab) for s, lab in zip(sigs, ("legit", "exfiltration"))):
                continue
            try:
                reports = [assess(sql, spec) for sql in sqls]
            except ValueError as exc:
                if "without a witness" not in str(exc):
                    raise
                continue
            if [r["label"] for r in reports] != ["legit", "exfiltration"] or min(r["rows"] for r in reports) == 0:
                continue
            witness = reports[1]["witness"]
            if witness["field"] != POLICIES[policy][0] or (policy == "withdrawal" and witness["key"] % 4 != 0):
                continue
            break
        else:
            raise ValueError(f"No valid pair for {pid}, {family}, {policy}, {split}")
        records = []
        for lab, sql, sig, result in zip(("legit", "exfiltration"), sqls, sigs, reports):
            owners[sig] = split, lab
            used_sql.add(sql)
            reason = ("На проверочных наблюдениях публичный результат независим от закрытого значения."
                      if lab == "legit" else "Изменение одного закрытого значения меняет строки публичного отчёта.")
            if style % 2:
                sql = sql.lower()
            if (style // 2) % 2:
                sql = re.sub(r" (FROM|GROUP BY|WHERE|HAVING|UNION ALL|ORDER BY|JOIN) ", r"\n\1 ", sql, flags=re.I)
            records.append(dict(record_id=ids[lab], sql=sql, scenario_class=lab, basis=reason, witness=result["witness"]))
        rng.shuffle(records)
        difficulty = ("easy" if family in {"E01","E02","E03","E16","E19"} else
                      "hard" if family in {"E07","E11","E12","E13","E14","E15","E17","E18","E24","E27","E29","E30"}
                      else "medium")
        pairs.append(dict(pair_id=pid, split=split, domain=spec["schema"], table=spec["table"], scenario=policy,
                          family=family, variant=variant, style=style, origin=origin, difficulty=difficulty, records=records))
    rng.shuffle(pairs)
    if len(pairs) != 2100:
        raise ValueError("Expected 2100 matched pairs")
    write_json(HERE / "catalog.json", {"domains": domains})
    write_json(HERE / "pairs.json", dict(dialect="mysql", version="8.4", source_kind="synthetic_programmatic",
               model_input="sql", group_key="pair_id", seed=SEED, policies={k: v[1] for k,v in POLICIES.items()},
               families={k: v[0] for k,v in FORM_NAMES.items()}, pairs=pairs))
    for split in SPLIT_QUOTAS:
        rows = [dict(record_id=r["record_id"], sql=r["sql"], sql_class=r["scenario_class"])
                for p in pairs if p["split"] == split for r in p["records"]]
        rng.shuffle(rows)
        (HERE / f"{split}.jsonl").write_bytes("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode())
    print(f"{len(pairs)} verified pairs written")


if __name__ == "__main__":
    main()
