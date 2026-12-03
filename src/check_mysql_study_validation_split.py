"""Verify development validation against training, provenance ledgers and reserved contracts."""
import json
from collections import Counter, defaultdict

from mysql_corpus_design import FORMS, KEYS, POOLS, read_gz
from mysql_corpus_events import template_for
from mysql_superviz_registry import _bookstore, _reservations
from prepare_mysql_joint_split import HASH_TYPES, OLD_VERSION, read_csv, signatures
from prepare_mysql_study_training import require
from register_mysql_study_training import PARENT, PUBLIC_DOMAINS
from storage import ROOT, file_hash


CORPUS = ROOT / "data/scenarios/mysql_corpus_v1"
STUDY = ROOT / "data/scenarios/mysql_reference_study_v1"
GROUPED = ROOT / "results/mysql_grouped_split"
ADMISSION = ROOT / "results/mysql_admission/members.csv.gz"
IDS = ("id", "source_id", "input_source_id", "source_parent_id", "parent_id", "parent", "anchor_id")


def _record(event, ref):
    raw = event["input"]
    require(str(raw["dialect"]).lower() in {"mysql", "mysql-8.4"}, "Unexpected dialect")
    item = dict(ref, id=event["id"], application=raw["application"], operation=raw["operation"],
                component=event.get("group"), family=ref.get("family", event.get("family")),
                pair=ref.get("pair", event.get("pair")), reference_group=ref.get("group"))
    require(all(item.get(k) for k in ("id", "application", "operation")), "Incomplete split identity")
    for field in ("sql", "template"):
        require(bool(raw.get(field)), "Missing SQL or trusted template")
        for kind, value in zip(HASH_TYPES, signatures(raw[field]), strict=True):
            item[field + "_" + kind] = value
    return item


def _keys(rows):
    keys = defaultdict(set)
    for r in rows:
        keys["lineage"].update(r[k] for k in IDS if r.get(k))
        for k in ("pair", "component", "witness_group", "family"):
            if r.get(k):
                keys[k].add(r[k])
        if r.get("reference_group"):
            keys["component"].add(r["reference_group"])
        app = r["application"].casefold()
        keys["application"].add(app)
        if r.get("operation"):
            keys["operation"].add((app, r["operation"].casefold()))
        if r.get("campaign"):
            keys["campaign"].add((app, r["campaign"].casefold()))
        for kind in HASH_TYPES:
            for f in ("sql_", "template_"):
                if r.get(f + kind):
                    keys[kind].add(r[f + kind])
    return keys


def _disjoint(left, right, dimensions, scope):
    overlap = {k: len(left.get(k, set()) & right.get(k, set())) for k in dimensions}
    require(not any(overlap.values()), f"{scope}: overlapping keys {overlap}")
    return overlap


def _load_history(store):
    # Scored historical records expose only existing identifiers and exact digests.
    # Bound parameters, policy facts, targets and SQL payloads stay in PostgreSQL.
    with store.connect() as conn:
        spec = conn.execute("SELECT specification FROM nirs.mysql_releases WHERE release_id=%s",
                            (PARENT,)).fetchone()["specification"]
        rows = conn.execute("""SELECT r.record_id AS id, r.domain AS application, r.family,
            r.sql_sha256 AS sql_sha, encode(sha256(convert_to(o.template_sql,'UTF8')),'hex') AS template_sha,
            r.metadata->>'source_operation_id' AS operation, r.metadata->>'component' AS component,
            r.metadata->'source_metadata'->'observation'->>'pair' AS pair,
            r.metadata->'source_metadata'->'observation'->'reference'->>'parent_id' AS parent_id,
            r.metadata->'source_metadata'->>'campaign' AS campaign, r.data_role AS role
            FROM nirs.mysql_records r JOIN nirs.mysql_operations o USING (release_id, operation_id)
            WHERE r.release_id=%s""", (PARENT,)).fetchall()
    audit = spec["audit"]
    files = {GROUPED/"members.csv.gz": spec["membership_artifact"],
             GROUPED/"superviz_members.csv.gz": audit["public_membership_artifact"],
             GROUPED/"historical_conflicts.json": audit["historical_conflict_artifact"],
             ADMISSION: audit["historical_registry_sha256"]}
    for path, digest in files.items():
        require(file_hash(path) == digest, f"Historical fingerprint ledger has changed: {path.name}")
    members = read_csv(GROUPED/"members.csv.gz")
    require(len(members) == len(rows) == 8000 and
            {(r["id"], r["role"], r["component"], r["application"]) for r in members} ==
            {(r["id"], r["role"], r["component"], r["application"]) for r in rows},
            "Frozen historical membership and registered metadata differ")
    return rows, members, read_csv(GROUPED/"superviz_members.csv.gz"), audit


def _role_rows(rows, role, public, members):
    public_by_id = {r["id"]:r for r in public if r["role"] == role}
    allowed = {r["id"]:r for r in members if r["role"] == role and r["source"] == "superviz26"}
    require(set(public_by_id) == set(allowed), "Historical public role manifests differ")
    ids, seen_public, contexts, result = set(), set(), [], []
    for row in rows:
        ref = row["study_reference"]
        rid = row["id"]
        require(rid not in ids and ref["id"] == rid and ref["role"] == role, "Duplicate ID or incorrect reference role")
        ids.add(rid)
        item = _record(row, ref)
        if item["application"].casefold() in PUBLIC_DOMAINS:
            require(rid in allowed, "Public ID does not belong to this role")
            source = public_by_id[rid]
            require(all(item[f + k] == source[f + k] for f in ("sql_", "template_") for k in HASH_TYPES) and
                    item["application"].casefold() == source["application"].casefold() and
                    item["operation"].casefold() == source["operation"].casefold() and
                    row["target"] == source["label"] == allowed[rid]["label"] and
                    row["group"] == allowed[rid]["component"] and ref["source_id"] == ref["input_source_id"] == rid,
                    "Public event differs from frozen source fingerprints, lineage or grouping")
            item.update(campaign=source["campaign"], anchor_id=source["anchor_id"])
            seen_public.add(rid)
        else:
            require(ref.get("pair") and ref.get("family") and ref.get("source_id") and ref.get("input_source_id"),
                    "Missing contextual family, pair or source lineage")
            contexts.append(item)
        result.append(item)
    require(seen_public == set(allowed), "Missing registered public events")
    return result, contexts


def _training_parents(train_context):
    path = CORPUS / "train/parents.jsonl.gz"
    manifest = json.loads((CORPUS/"manifest.json").read_bytes())
    require(file_hash(path) == manifest["sha256"]["train/parents.jsonl.gz"], "Historical training parent digest differs")
    parents = read_gz(path)
    expected = {r["source_parent_id"] for r in train_context if r.get("source_parent_id")}
    require(len(parents) == len(expected) and {r["id"] for r in parents} == expected and
            all(r["role"] == "train" for r in parents), "Training parent set differs from study lineage")
    return [_record(r, r["reference"]) for r in parents]


def _template_keys(templates):
    values = {k:set() for k in HASH_TYPES}
    for template in set(templates):
        # A bound integer and a placeholder can have different structural fingerprints.
        for text in (template, template.replace("?", "137")):
            for k, h in zip(HASH_TYPES, signatures(text), strict=True):
                values[k].add(h)
    return values


def _contract_checks(fresh, members):
    templates = set()
    historical_apps = {(r["role"], r["application"]) for r in members if r["source"] == "context"}
    for role, app in historical_apps:
        for level in ("easy", "medium", "hard"):
            for index in POOLS[app]:
                case = dict(role=role, level=level, application=app, report=FORMS[role,level][index].name)
                templates.update(template_for(case, mode) for mode in KEYS)
    grammar = _disjoint(fresh, _template_keys(templates), HASH_TYPES, "Historical contextual report catalog")
    pilot_templates = set()
    pilot_apps, pilot_operations = set(), set()
    passports = json.loads((ROOT/"data/scenarios/mysql_pilot/passports.json").read_bytes())
    for card in passports:
        pilot_templates.update([card["base_template"], card["sql_template"]])
        pilot_apps.add(card["application"])
        pilot_operations.add((card["application"], card["operation"]))
    obfuscated = json.loads((ROOT/"data/pilots/mysql_obfuscation_v2/contracts.json").read_bytes())
    pilot_apps.add("records_service")
    for contract in obfuscated["contracts"]:
        pilot_operations.add(("records_service", contract["id"]))
        pilot_templates.update(contract["lookup"][k]["template"] for k in ("direct", "indirect"))
    effects = json.loads((ROOT/"data/scenarios/mysql_effect_pilot/contracts.json").read_bytes())
    for app, contract in effects["applications"].items():
        pilot_apps.add(app)
        pilot_templates.update(contract["forms"])
        pilot_operations.update((app, op) for op in contract["routes"])
    report = json.loads((ROOT/"docs/fixtures/mysql_report_reference_pilot.json").read_bytes())["contract"]
    pilot_templates.update(v["template"] for v in report["sql_profiles"].values())
    pilot = _template_keys(pilot_templates)
    pilot.update(application=pilot_apps, operation=pilot_operations)
    return dict(historical_templates=len(templates), historical_catalog_overlaps=grammar,
                pilot_templates=len(pilot_templates),
                pilot_overlaps=_disjoint(fresh, pilot, (*HASH_TYPES,"application","operation"), "Pilot catalogs"))


def check_boundaries(store, train, validation):
    history, members, public, audit = _load_history(store)
    training, train_ctx = _role_rows(train, "train", public, members)
    val, val_ctx = _role_rows(validation, "validation", public, members)
    require((len(training),len(train_ctx),len(val),len(val_ctx)) == (5600,4200,1200,900), "Unexpected role sizes")
    parents = _training_parents(train_ctx)
    used = _keys(training + parents)
    heldout, fresh = _keys(val), _keys(val_ctx)
    shared_apps = used["application"] & heldout["application"]
    require(shared_apps == PUBLIC_DOMAINS, "Only the two fixed Superviz26 domains may span train and validation")
    split = _disjoint(used, heldout,
                      ("lineage","pair","component","witness_group","family","operation","campaign",*HASH_TYPES),
                      "Train plus parents vs validation")
    design = json.loads((STUDY/"design.json").read_bytes())
    expected = {(f["application"], f[k]) for f in design["heldout_families"] if f["role"] == "validation"
                for k in ("entitlement_operation","report_operation")}
    require(fresh["operation"] == expected and fresh["family"] == {a for a,_ in expected}
            and all(r["family"] == r["application"] and r["component"] == "ctx/val/" + r["family"] for r in val_ctx),
            "Validation operations or group differ from reserved contextual families")
    pair_members = defaultdict(list)
    for r in val_ctx:
        pair_members[r["pair"]].append(r)
    require(len(pair_members) == 450 and all(len(p) == 2 and
            sum(r["target"] == "legit" for r in p) == 1 and len({(r["component"],r["operation"]) for r in p}) == 1
            for p in pair_members.values()), "Broken validation pair or group")
    reserved_apps = {f["application"] for f in design["heldout_families"] if f["role"] == "test"}
    require(not (used["application"] | heldout["application"]) & reserved_apps, "Final application reservation reused")
    require({r["source_id"] for r in train_ctx} == {r["id"] for r in members if r["role"]=="train" and r["source"]=="context"},
            "Study training context differs from assigned historical train IDs")

    admission = read_csv(ADMISSION)
    prior = _keys(admission)
    legacy = _disjoint(fresh, prior, ("lineage","pair","component","application","operation",*HASH_TYPES),
                       "New context vs historical admission inventory")
    historical = _disjoint(fresh, _keys(history),
                           ("lineage","pair","component","family","application","operation","sha"),
                           "New context vs registered historical v3")
    pub = [r for r in public if r["role"] == "validation"]
    public_dims = ("lineage", "operation", "campaign", *HASH_TYPES)
    past_train = [r for r in admission if r["source"]=="superviz26" and r["version"]==OLD_VERSION and r["previous_role"]=="train"]
    v3_public = _disjoint(fresh, _keys(public), public_dims, "New context vs full public v3 ledger")
    old_training = _disjoint(_keys(pub), _keys(past_train), public_dims, "Public validation vs older public training pool")
    final_public = _disjoint(heldout, _keys([r for r in public if r["role"]=="test"]), public_dims,
                             "Validation vs final public ledger")
    conflicts = json.loads((GROUPED/"historical_conflicts.json").read_bytes())
    ambiguous = set(conflicts["conflicting_sql_sha256"])
    require(not heldout["sha"] & ambiguous, "Validation contains a source label conflict")
    reservations = _reservations(val, val)
    require(reservations["evidence_sha256"] == audit["reservations"]["evidence_sha256"],
            "Diagnostic reservation ledger differs from original")
    external = _bookstore(val)
    require(not any(external[k] for k in ("shared_ids","shared_exact_sql","shared_rendered_hashes_with_selected_sql_or_template"))
            and not any(external["shared_pilot_template_fingerprints"].values()), "External pilot overlap")
    return dict(training_rows=len(training), training_lineage_parents=len(parents), validation_rows=len(val),
                new_contextual_rows=len(val_ctx), new_contextual_pairs=len(pair_members),
                retained_historical_validation_rows=len(pub), shared_public_applications=sorted(shared_apps),
                validation_operations=len(heldout["operation"]), validation_scoped_campaigns=len(heldout["campaign"]),
                train_plus_parents_intersections=split, historical_admission_rows=len(admission),
                new_context_admission_intersections=legacy, historical_v3_rows=len(history),
                new_context_v3_metadata_and_exact_intersections=historical,
                new_context_v3_public_intersections=v3_public, public_vs_historical_train_intersections=old_training,
                validation_vs_final_public_intersections=final_public, source_conflicts=len(ambiguous),
                validation_source_conflicts=0, reserved_final_applications=len(reserved_apps),
                catalog_checks=_contract_checks(fresh, members), diagnostic_reservations=reservations,
                external_pilot=external, contextual_rows_by_app=dict(Counter(r["application"] for r in val_ctx)))
