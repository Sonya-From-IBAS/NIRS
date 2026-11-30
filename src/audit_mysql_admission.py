"""Inventory of existing MySQL IDs and a development-only availability probe."""
import csv
import gzip
import hashlib
import io
import json
from collections import Counter, defaultdict
from itertools import combinations

import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score
from sklearn.tree import DecisionTreeClassifier

from data_audit import lexical_template
from diagnose_mysql_group_models import BATCH, admitted_pairs
from ml_models import SEED
from mysql_effect_pilot import DATA, OUT as PILOT_RESULTS, digest, load_facts
from plan_mysql_family_splits import emit_csv, read_lines, split_shape
from prepare_mysql_first_batch import load_json, write_json
from split_protocol import UnionFind
from storage import ROOT, Storage

OUT = ROOT / "results/mysql_admission"
AUDIT = ROOT / "results/multiclass_stage2"
LABELS = ("legit", "sqli", "privilege", "exfiltration", "obfuscated")
FLAGS = ("sql", "template", "operation", "supplied_params", "type_hint", "request", "policy", "actor",
         "technical_permission", "result_destination", "recipient_fact", "rights_change")
WORKING = {"provided_sqli", "context_pairs"}
PUBLIC = "logged_sql_control"


def sha(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def table(path, delimiter=","):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f, delimiter=delimiter))


def save_gz(path, rows):
    with path.open("wb") as raw, gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as gz:
        with io.TextIOWrapper(gz, encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


def record(oid, source, version, app, family, source_label, sql, template="", **fields):
    row = dict(id=oid, source=source, version=version, application=app, family=family, source_label=source_label,
               label=source_label, status="", operation="", campaign="", pair="", parent="", old_group="",
               previous_role="", evaluated_in_db=0, parameter_origin="", masking_review="",
               sql_sha=sha(sql), sql_lex=sha(lexical_template(sql)), sql_shape=split_shape(sql),
               template_sha=sha(template) if template else "", template_lex=sha(lexical_template(template)) if template else "",
               template_shape=split_shape(template) if template else "")
    flags = fields.pop("flags", {})
    row.update(fields)
    row.update({"has_" + k: int(bool(v)) for k, v in {**dict.fromkeys(FLAGS, False),
                                                       "sql": bool(sql), "template": bool(template), **flags}.items()})
    return row


def mysql_release():
    published = load_json(AUDIT / "summary.json")
    version = published["versions"]["mysql"]
    expected = sum(published["coverage_by_corpus"][k]["rows"] for k in ("superviz26", "controlled_sqli"))
    with Storage().connect() as c:
        c.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
        active = c.execute("SELECT release_id FROM nirs.mysql_active_release WHERE scope='sqli_mysql'").fetchone()
        if not active or active["release_id"] != version:
            raise ValueError("Active release differs from the pinned deployment")
        # Use immutable source IDs and observed fields. Only the existence of historical predictions is read.
        selected = c.execute((ROOT / "src/multiclass_preparation_ids.sql").read_text(encoding="utf-8")).fetchall()
        historical = {r["observation_id"] for r in selected if r["source"] == "controlled-stage5"}
        release_ids = {r["observation_id"] for r in selected if r["source"] != "controlled-stage5"}
        sql = """SELECT r.record_id,r.source_id,r.domain,r.family,r.target,r.sql_text,r.sql_sha256,r.operation_id,
            r.data_role,r.parameter_origin,r.parameters IS NOT NULL supplied,r.metadata->>'campaign' campaign,
            o.template_sql,COALESCE(o.parameter_types <> '{}'::jsonb,false) type_hint,
            p.record_id IS NOT NULL evaluated
            FROM nirs.mysql_records r LEFT JOIN nirs.mysql_operations o USING(release_id,operation_id)
            LEFT JOIN (SELECT DISTINCT record_id FROM nirs.mysql_predictions WHERE release_id=%s) p ON p.record_id=r.record_id
            WHERE r.release_id=%s ORDER BY r.record_id"""
        rows = []
        with c.cursor(name="admission_mysql") as cur:
            cur.execute(sql, (version, version))
            for r in cur:
                source = r["source_id"].split(":")[0]
                status = PUBLIC if source == "superviz26" else "provided_sqli"
                if not r["template_sql"] or (status == "provided_sqli" and not r["supplied"]):
                    status = "missing_contract"
                row = record(r["record_id"], source, version, r["domain"], r["family"], ("legit", "sqli")[r["target"]],
                             r["sql_text"], r["template_sql"] or "", status=status, operation=r["operation_id"] or "",
                             campaign=r["campaign"] or "", previous_role=r["data_role"], evaluated_in_db=int(r["evaluated"]),
                             parameter_origin=r["parameter_origin"], flags=dict(operation=bool(r["operation_id"]),
                             supplied_params=r["supplied"], type_hint=r["type_hint"]))
                if row["sql_sha"] != r["sql_sha256"]:
                    raise ValueError("SQL checksum mismatch")
                rows.append(row)
        if len(rows) != expected or release_ids != {r["id"] for r in rows} or len(historical) != 300:
            raise ValueError("Candidate IDs differ from the original database selection")
        duplicates = c.execute("""SELECT COUNT(*) AS n FROM (
            SELECT 1 FROM nirs.mysql_records WHERE release_id=%s
            GROUP BY domain,operation_id,sql_sha256,parameters HAVING COUNT(*)>1
            ) duplicates""", (version,)).fetchone()["n"]
        if duplicates:
            raise ValueError("Repeated observable SQLi inputs need a label and multiplicity review")
    reviewed = table(BATCH.parent / "mysql_pilot/superviz26_review_30.csv")
    by_sql = {(r["application"], r["sql_sha"]): r for r in rows if r["source"] == "superviz26"}
    linked = []
    for v in reviewed:
        r = by_sql.get((v["domain"], v["sql_sha256"]))
        if v["obfuscated_accepted"] != "False":
            raise ValueError("Masking review changed")
        if r:
            r["masking_review"] = "source_sqli_masking_unconfirmed"
        linked.append(dict(source_occurrence=f"sv26:{v['domain']}:{v['cached_row']}", sql_sha=v["sql_sha256"],
                           release_id=r["id"] if r else "", disposition="masking_unconfirmed"))
    return rows, historical, linked


def old_scenarios(ids):
    review = {r["variant_id"]: r for r in table(BATCH.parent / "mysql_pilot/historical_pair_review.csv")}
    version = load_json(ROOT / "results/stage5/import_report.json")["dataset_version_id"]
    rows = []
    for obj in read_lines(BATCH.parent / "corpus_v1.jsonl"):
        oid = obj["observation_id"]
        if oid not in ids:
            continue
        group, ctx = obj["grouping"], obj["context"]
        ann = next(a for a in obj["annotations"] if a["annotation_id"] == obj["current_annotation_id"])
        op = ctx["application_operation"]["value"]["operation_id"]
        source_label = "legit"
        if ann["target_label"]:
            source_label = "obfuscated" if group["parent_observation_ids"] else (
                "privilege" if "privilege_escalation" in ann["threat_tags"] else "exfiltration")
        supported = source_label
        if source_label == "obfuscated":
            v = review[oid]
            if v["masking_confirmed"].lower() not in {"false", "0", "no"}:
                raise ValueError("Historical masking decision changed")
            supported = v["supported_class"]
        def known(k):
            f = ctx[k]
            return f["availability"] == "known" and f["available_before_decision"] and f["value"] is not None
        rows.append(record(oid, "controlled-stage5", version, op.split(".")[0], group["group_id"], source_label,
                           obj["sql"]["text"], status="legacy_missing_contract", label=supported, operation=op,
                           parent="|".join(group["parent_observation_ids"]), old_group=group["group_id"],
                           pair=group["scenario_id"], previous_role="previous_scenario_corpus", parameter_origin="absent",
                           masking_review="mechanism_only" if oid in review else "",
                           flags=dict(operation=known("application_operation"), policy=known("policy"),
                                      actor=known("active_role"), technical_permission=known("permissions"))))
    if {r["id"] for r in rows} != ids or {r["id"] for r in rows if r["source_label"] == "obfuscated"} != review.keys():
        raise ValueError("Incomplete historical ID crosswalk")
    return rows


def context_examples():
    catalog = load_json(DATA / "contracts.json")
    legacy = admitted_pairs()
    facts = load_facts(legacy, catalog)
    families = {r["id"]: r["family"] for r in table(BATCH / "training_membership.csv")}
    pilot = load_json(PILOT_RESULTS / "run.json")
    current = load_json(BATCH / "manifest.json")["version"]
    for role, filename in [("context_pairs", "development_fit"), ("opened_pilot", "unseen_development_app")]:
        path = DATA / (filename + ".jsonl")
        version = digest(path)
        if version != pilot["sha256"][path.relative_to(BATCH.parent).as_posix()]:
            raise ValueError("Pilot file hash mismatch")
        for r in read_lines(path):
            if r["role"] != filename:
                raise ValueError("Pilot scope mismatch")
            yield context_record(r, "effect_pilot", version, r["input"]["operation"], role, facts)
    for r in legacy:
        yield context_record(r, "mysql_batch02", current, families[r["id"]], "context_pairs", facts)


def context_record(r, source, version, family, status, facts):
    i = r["input"]
    destination, recipient, rights = facts[i["application"], i["operation"]]
    return record(r["id"], source, version, i["application"], family, r["target"], i["sql"], i["template"],
                  operation=i["operation"], status=status, pair=r["pair"], old_group=r["group"],
                  previous_role="opened_development" if status == "opened_pilot" else "development_fit",
                  parameter_origin="provided", flags=dict(operation=True, supplied_params=i["values"] is not None,
                  type_hint=bool(i["parameter_contract"]), request=bool(i["request"]), policy=bool(i["policy"]),
                  actor=bool(i["actor_role"]), technical_permission=bool(i["technical_permission"]),
                  result_destination=destination != "unknown", recipient_fact=recipient != "unknown",
                  rights_change=rights != "unknown"))


def group_and_mark(rows):
    uf, seen = UnionFind(len(rows)), {}
    by_id = {r["id"]: i for i, r in enumerate(rows)}
    if len(by_id) != len(rows):
        raise ValueError("Duplicate observation ID")
    exposed_campaigns = set()
    for i, r in enumerate(rows):
        keys = [("app", r["application"]), ("operation", r["application"], r["operation"]),
                ("family", r["application"], r["family"]), ("pair", r["pair"]), ("old", r["old_group"]),
                ("campaign", r["application"], r["campaign"])]
        for part in ("sha", "lex", "shape"):
            keys.extend((part, r[prefix + part]) for prefix in ("sql_", "template_"))
        for key in keys:
            if key[-1]:
                uf.union(i, seen.setdefault(key, i))
        for parent in r["parent"].split("|"):
            if parent:
                uf.union(i, by_id[parent])
        if r["campaign"] and (r["previous_role"] != "unused_reservoir" or r["evaluated_in_db"]):
            exposed_campaigns.add((r["application"], r["campaign"]))
    groups = defaultdict(list)
    for i, r in enumerate(rows):
        groups[uf.find(i)].append(r)
    for members in groups.values():
        gid = "mc_" + sha("\n".join(sorted(r["id"] for r in members)))[:24]
        exposed = any(r["previous_role"] != "unused_reservoir" or r["evaluated_in_db"] for r in members)
        for r in members:
            r.update(component=gid, component_seen=int(exposed),
                     campaign_seen=int((r["application"], r["campaign"]) in exposed_campaigns) if r["campaign"] else "",
                     permitted_role=("development_fit" if r["status"] in WORKING else
                                     "development_partial_context" if r["status"] == PUBLIC else "excluded_from_fit"))
    return rows


def availability_probe(rows):
    scores, confusion = [], []
    cohorts = {"provided": [r for r in rows if r["status"] in WORKING],
               "with_public": [r for r in rows if r["status"] in WORKING | {PUBLIC}],
               "known_context_attacks": [r for r in rows if r["status"] == "context_pairs" and r["label"] != "legit"]}
    for cohort, selected in cohorts.items():
        labels = [label for label in LABELS if any(r["label"] == label for r in selected)]
        y = np.array([r["label"] for r in selected])
        groups = np.array([r["component"] for r in selected])
        for variant in ("prior", "field_presence", "presence_plus_recovery"):
            x = np.array([[r["has_" + k] for k in FLAGS] + (
                [int(r["parameter_origin"] == "recovered")] if variant == "presence_plus_recovery" else [])
                for r in selected], dtype=np.uint8)
            out = np.empty(len(y), dtype=object)
            def measure(group, test, missing):
                yt, yp = y[test], out[test].astype(str)
                local = [l for l in labels if l in set(yt)]
                scores.append(dict(cohort=cohort, model=variant, component=group, rows=len(yt),
                                   groups=len(set(groups[test])), true_classes="|".join(local), missing_in_fit=missing,
                                   accuracy=accuracy_score(yt, yp),
                                   macro_f1=f1_score(yt, yp, labels=local, average="macro", zero_division=0),
                                   macro_recall=recall_score(yt, yp, labels=local, average="macro", zero_division=0)))
                cm = confusion_matrix(yt, yp, labels=labels)
                for i, l in enumerate(labels):
                    confusion.append(dict(cohort=cohort, model=variant, component=group, label=l,
                                          **{v: int(cm[i, labels.index(v)]) if v in labels else 0 for v in LABELS}))
            unsupported = set()
            for group in sorted(set(groups)):
                test = groups == group
                if test.all():
                    raise ValueError("Insufficient independent groups")
                model = DummyClassifier(strategy="most_frequent") if variant == "prior" else DecisionTreeClassifier(
                    max_depth=3, class_weight="balanced", random_state=SEED)
                out[test] = model.fit(x[~test], y[~test]).predict(x[test])
                missing = set(y[test]) - set(y[~test])
                unsupported |= missing
                measure(group, test, "|".join(sorted(missing)))
            measure("ALL", np.ones(len(y), dtype=bool), "|".join(sorted(unsupported)))
    return scores, confusion


def inventory(rows):
    totals = []
    for scope, selected in [("provided", [r for r in rows if r["status"] in WORKING]),
                            ("with_public", [r for r in rows if r["status"] in WORKING | {PUBLIC}])]:
        for label in LABELS:
            part = [r for r in selected if r["label"] == label]
            totals.append(dict(scope=scope, label=label, rows=len(part), unique_sql=len({r["sql_sha"] for r in part}),
                               app_or_package=len({r["application"] for r in part}),
                               scoped_families=len({(r["application"], r["family"]) for r in part}),
                               distinct_sql_shapes=len({r["sql_shape"] for r in part}),
                               components=len({r["component"] for r in part}), grouped_development_rows=len(part),
                               unseen_component_rows=sum(not r["component_seen"] for r in part), new_validation=0, closed_test=0,
                               independent=0, independent_target=300,
                               **{k: sum(r["has_"+k] for r in part) for k in FLAGS}))
    return totals


def structure_links(rows):
    by_signature = defaultdict(set)
    for r in rows:
        for k in ("sha", "lex", "shape"):
            for prefix in ("sql_", "template_"):
                if r[prefix+k]:
                    by_signature[k, r[prefix+k]].add(r["application"])
    counts = defaultdict(Counter)
    for (k, _), apps in by_signature.items():
        for pair in combinations(sorted(apps), 2):
            counts[pair][k] += 1
    return [dict(first=a, second=b, shared_exact=cnt["sha"], shared_lexical=cnt["lex"], shared_shapes=cnt["shape"])
            for (a, b), cnt in sorted(counts.items())]


def presence_profiles(rows):
    keys = ["source", "status", "label", "parameter_origin"] + ["has_" + k for k in FLAGS]
    counts = Counter(tuple(r[k] for k in keys) for r in rows)
    return [{**dict(zip(keys, v)), "rows": n} for v, n in sorted(counts.items())]


def reserve(rows):
    dest = OUT / "independent"
    dest.mkdir(parents=True, exist_ok=True)
    slots = load_json(BATCH.parent / "mysql_pilot/diagnostic_reservations.json")["applications"]
    review = [r for r in table(AUDIT / "review_queue.csv") if r["corpus"] == "sqlstateguard"]
    observed = {r["sql_sha"] for r in rows}
    candidates = [dict(id=r["id"], version=r["version"], label=r["primary_class"], source=r["source"],
                       component=r["component"], sql_sha=r["sql_sha256"], current_exact_overlap=int(r["sql_sha256"] in observed),
                       historical_component_fit=r["component_fit_overlap"], historical_shape_fit=r["coarse_shape_fit_overlap"],
                       status="candidate_only", reason="dialect_and_context_unconfirmed")
                  for r in review]
    if len(candidates) != 50:
        raise ValueError("SQLStateGuard review queue changed")
    if {r["id"] for r in rows} & {r["id"] for r in candidates}:
        raise ValueError("Reserved ID used in main inventory")
    plans = table(BATCH.parent / "mysql_split_plan/family_quotas.tsv", "\t")
    closed = [r for r in plans if r["role"] != "train"]
    if {r["application"] for r in rows} & {app for p in closed for app in p["applications"].split(",")}:
        raise ValueError("Reserved application occurs in main inventory")
    plans = [dict(kind="contract_family", role=r["role"], family=r["family"], applications=r["applications"],
                   planned_pairs=sum(int(r[k]) for k in ("easy", "medium", "hard")) if r["role"] != "diagnostic" else "",
                   accepted_ids=0, shape_count="", shape_overlap_rows="") for r in closed]
    forms = defaultdict(set)
    for p in load_json(BATCH.parent / "mysql_pilot/passports.json"):
        role = {"diagnostic_reserved": "diagnostic", "main_test_reserved": "test"}.get(p["reservation"])
        if role:
            for s in (p["base_template"], p["base_template"].replace("?", "1")):
                forms[role, p["selector_family"]].add(split_shape(s))
    for (role, family), shapes in sorted(forms.items()):
        plans.append(dict(kind="reserved_form", role=role, family=family, applications="", planned_pairs="",
                          accepted_ids=0, shape_count=len(shapes),
                          shape_overlap_rows=sum(r["sql_shape"] in shapes or r["template_shape"] in shapes for r in rows)))
    emit_csv(OUT / "planned_groups.csv", list(plans[0]), plans)
    emit_csv(dest / "candidate_ids.csv", list(candidates[0]), candidates)
    write_json(dest / "reservation.json", dict(scope="never use for fitting, validation or main test",
               target_per_class={l: 300 for l in LABELS}, target_per_difficulty_per_class=100,
               accepted_per_class={l: 0 for l in LABELS}, reserved_contracts=slots,
               superviz26="Only independently verified previously unseen applications or families",
               sqlstateguard="Historical shortlist only; no new IDs certified", nirs="archived"))


def main():
    rows, old_ids, linked = mysql_release()
    rows.extend(old_scenarios(old_ids))
    rows.extend(context_examples())
    group_and_mark(rows)
    if any(not r["component_seen"] for r in rows):
        raise ValueError("A potentially fresh component requires separate review before assigning a role")
    coverage = inventory(rows)
    scores, matrices = availability_probe(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    save_gz(OUT / "members.csv.gz", rows)
    for name, items in [("coverage", coverage), ("availability_scores", scores), ("availability_confusion", matrices),
                        ("masking_crosswalk", linked), ("group_links", structure_links(rows)),
                        ("presence_profiles", presence_profiles(rows))]:
        emit_csv(OUT / (name + ".csv"), list(items[0]), items)
    reserve(rows)
    write_json(OUT / "run.json", dict(scope="development admission audit; PostgreSQL read only", rows=len(rows),
               status_counts=dict(Counter(r["status"] for r in rows)), versions=sorted({r["version"] for r in rows}),
               grouping="application/package, scoped operation/family/campaign, pair, prior component, parent, exact/lexical/masked SQL or template",
               model="DecisionTreeClassifier(max_depth=3, class_weight=balanced); leave one connected component out",
               seed=SEED, availability_flags=FLAGS, closed_validation_rows=0, closed_test_rows=0,
               confirmed_independent_rows=0, nirs="archived", sqlstateguard="separate shortlist only"))


if __name__ == "__main__":
    main()
