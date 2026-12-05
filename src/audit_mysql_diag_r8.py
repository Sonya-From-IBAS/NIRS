"""Screen the closed MySQL diagnostic batch against its siblings and registered history."""
import json
from collections import Counter, defaultdict
from itertools import combinations

from audit_mysql_batch_contract_reservations import audit_contracts
from audit_mysql_o13_isolation import LABELS, PRIOR, PROMPT_ROLES, _extra_ledgers, _prompt_screen
from audit_mysql_p10_isolation import _intersections, audit_registered_history
from check_mysql_reference_study_plan import DESIGN as STUDY, check as check_study
from check_mysql_study_validation_split import GROUPED, _contract_checks, _keys, _record
from freeze_mysql_diag_r8 import DESIGN, LEVELS, SCREEN, VERSION, contracts, group, source
from mysql_batch_reservation import FIELDS, load_reserved_keys
from mysql_diagnostic_reserve_inventory import _diagnostic_admissions, _release_roles, _table
from prepare_mysql_joint_split import HASH_TYPES, read_csv
from storage import ROOT, Storage, file_hash


def _case_groups(members):
    """Only members of one case may reuse its parent or its exact bound SQL."""
    events = set()
    parent_owner, sql_owner = {}, {}
    cases = defaultdict(list)
    for row in members:
        case, parent = row["pair"], row["parent_id"]
        if not case or not parent or row["id"] in events:
            raise ValueError("Missing or repeated diagnostic identity")
        events.add(row["id"])
        if parent_owner.setdefault(parent, case) != case or sql_owner.setdefault(row["sql_sha"], case) != case:
            raise ValueError("A different case shares a parent or bound SQL")
        cases[case].append(row)
    if events & (set(cases) | set(parent_owner)) or set(cases) & set(parent_owner):
        raise ValueError("Event, case and source parent identities must be distinct")
    for siblings in cases.values():
        if len({(r["family"], r["form"], r["level"], r["sql_sha"]) for r in siblings}) != 1:
            raise ValueError("Siblings span forms, operations or bound statements")
    return cases


def _family_intersections(by_family):
    # Compare bound statements and templates across both representations.
    # Cross-check opaque identifiers independently of which lineage column carried them.
    totals = Counter()
    sets = {family: _keys(rows) for family, rows in by_family.items()}
    for left, right in combinations(sets.values(), 2):
        totals.update(_intersections(left, right))
        opaque_left = left["lineage"] | left["pair"] | left["component"]
        opaque_right = right["lineage"] | right["pair"] | right["component"]
        totals["cross_role_opaque_id"] += len(opaque_left & opaque_right)
    return dict(totals)


def _within_batch(events, members, catalog):
    indexed = {r["family"]: r for r in catalog}
    forms = {(r["family"], f["id"]): f for r in catalog for f in r["forms"]}
    by_family, bound_shapes = defaultdict(list), defaultdict(set)
    if len(events) != 948 or len(members) != 948 or len(forms) != 24:
        raise ValueError("Unexpected diagnostic batch size or form count")
    for event, member in zip(events, members, strict=True):
        family = member["family"]
        form = forms.get((family, member["form"]))
        if not form:
            raise ValueError("Unregistered diagnostic form")
        row = indexed[family]
        if ((member["application"], member["operation"], member["component"], member["role"], member["source"])
                != (row["application"], row["operation"], group(row), "diagnostic", source(family))
                or member["level"] != form["difficulty"] or event["input"]["template"] != form["sql"]):
            raise ValueError("Diagnostic event lies outside its reserved contract or form")
        by_family[family].append(member)
        bound_shapes[(family, member["form"])].add(member["sql_shape"])
    cases = _case_groups(members)
    structures = {r["template_shape"] for r in members}
    if set(by_family) != set(indexed) or len(cases) != 516 or len(structures) != 24:
        raise ValueError("Incomplete diagnostic case, family or shape coverage")
    if any(len(shapes) != 1 for shapes in bound_shapes.values()) or len(set.union(*bound_shapes.values())) != 24:
        raise ValueError("Bound statements must preserve all twenty-four distinct form shapes")
    sizes = Counter((siblings[0]["family"], siblings[0]["level"], len(siblings)) for siblings in cases.values())
    expected = {(c["family"], level, size): n for c in catalog for level in LEVELS
                for size, n in ((3, 6), (2, 6), (1, c["base_per_difficulty"] - 12))}
    if sizes != expected:
        raise ValueError("Case-size distribution differs from the reserved allocation")
    summary = {family: dict(events=len(rows), cases=len({r["pair"] for r in rows}),
                            distinct_template_shapes=len({r["template_shape"] for r in rows}))
               for family, rows in by_family.items()}
    return dict(families=summary, cases=len(cases), distinct_bound_sql=len(cases),
                distinct_template_shapes=len(structures), distinct_bound_shapes=len(bound_shapes),
                cross=_family_intersections(by_family))


def _design_checks(keys, catalog, screen):
    reserved = load_reserved_keys()
    if (not screen["admissible"] or screen["design_sha256"] != file_hash(DESIGN)
            or any((field, r[field].casefold()) not in reserved for r in catalog for field in FIELDS)):
        raise ValueError("Unscreened batch or unprotected contract")
    working = GROUPED / "members.csv.gz"
    if file_hash(working) != json.loads((GROUPED / "audit.json").read_bytes())["membership_artifact"]:
        raise ValueError("Working membership has changed")
    try:
        grammar = _contract_checks(keys, read_csv(working))
    except ValueError as exc:
        grammar = {"requires_review": str(exc)}
    study = json.loads(STUDY.read_bytes())
    operations = {name for _, name in keys["operation"]}
    hits = sum(r["role"] != "diagnostic" and bool(r["family"] in keys["family"]
               or set(r["applications"].split(",")) & keys["application"]) for r in _table("quotas", "\t"))
    hits += sum(len(keys["family"] & set(values)) for values in study["train_families"].values())
    heldout = sum(r["application"] in keys["application"] or bool(operations & {
        r["report_operation"], r["entitlement_operation"]}) for r in study["heldout_families"])
    return dict(catalogs=grammar, study=check_study(study), design_sha256=file_hash(DESIGN),
                precollection_screen_sha256=file_hash(SCREEN), working_definition_or_family_hits=hits,
                heldout_application_or_operation_hits=heldout)


def _prior_memberships(admissions):
    expected = set()
    for name in (*PRIOR, "o13", "o14"):
        previous = json.loads((ROOT / f"results/mysql_diagnostic_{name}_v1/admission.json").read_bytes())
        spec = previous["spec"]
        expected.add(spec["release"])
        saved = admissions.get(spec["release"], {})
        if (previous["status"] != "admitted" or saved.get("membership_sha256") != spec["membership_sha256"]
                or saved.get("counts") != spec["counts"] or saved.get("groups") != len(spec["groups"])):
            raise ValueError("A prior diagnostic admission differs from the live registry")
    if expected != set(admissions):
        raise ValueError("Additional diagnostic release requires a source review")


def _usage(conn, ids, form_ids, sources):
    # Normalized SQL from these generic/MySQL prediction sources is covered by the
    # archive and MySQL scans, respectively. Check the execution ledgers as well.
    return conn.execute("""SELECT
        (SELECT count(*) FROM nirs.mysql_predictions WHERE record_id=ANY(%s)) AS mysql_predictions_with_ids,
        (SELECT count(*) FROM nirs.predictions WHERE observation_id=ANY(%s)) AS predictions_with_ids,
        (SELECT count(*) FROM nirs.dataset_members WHERE observation_id=ANY(%s)) AS dataset_members_with_ids,
        (SELECT count(*) FROM nirs.mysql_sources WHERE source_id=ANY(%s)) AS source_catalog_hits,
        (SELECT count(*) FROM nirs.mysql_operations WHERE lower(provenance->>'form')=ANY(%s)) AS named_catalog_forms,
        (SELECT count(*) FROM nirs.mysql_records WHERE lower(metadata#>>'{diagnostic_reference,form}')=ANY(%s)
           OR lower(metadata#>>'{study_reference,form}')=ANY(%s)) AS named_registered_forms,
        (SELECT count(*) FROM nirs.observations WHERE lower(grouping_json->>'template_id')=ANY(%s))
            AS named_archive_templates""", (ids, ids, ids, sources, form_ids, form_ids, form_ids, form_ids)).fetchone()


def audit_isolation(events, store=None):
    store = store or Storage()
    catalog, screen = contracts(), json.loads(SCREEN.read_bytes())
    members = [_record(event, event["reference"]) for event in events]
    within = _within_batch(events, members, catalog)
    keys = _keys(members)
    keys["scenario_sources"] = {r["source"] for r in members}
    designs = _design_checks(keys, catalog, screen)
    report = audit_registered_history(events, members, keys, designs, store, VERSION)
    extra = _extra_ledgers(keys, {"precollection_screen": screen})
    published = {**report["published_ledgers"], **extra}
    ledgers = screen["checked_ledgers"]
    if {r["path"] for r in ledgers} != set(published) - {"results/mysql_admission/independent/candidate_ids.csv"}:
        raise ValueError("The live isolation scan and the precollection ledgers differ")
    for prior in ledgers:
        checked = published[prior["path"]]
        if checked["sha256"] != prior["file_sha256"] or checked["rows"] != prior["rows"]:
            raise ValueError("A historical ledger differs from its precollection snapshot")
    with store.connect() as conn:
        conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
        names = audit_contracts(conn, catalog)
        roles = _release_roles(conn)
        if sorted(roles) != report["release_ids"]:
            raise ValueError("Release inventory changed during the diagnostic audit")
        prior, _ = _diagnostic_admissions(conn, roles, LABELS)
        _prior_memberships(prior)
        prompt = _prompt_screen(conn, keys)
        usage = _usage(conn, sorted(keys["lineage"] | keys["pair"] | keys["component"]),
                       sorted({r["form"].casefold() for r in members}), sorted(keys["scenario_sources"]))
    if prompt["requests"] != report["historical_usage"]["registered_requests"]:
        raise ValueError("Registered LLM requests changed during isolation screening")
    concerns = report["reasons"]
    if any(within["cross"].values()):
        concerns.append("shared_group_lineage_or_fingerprint_between_families")
    if not names["clear"] or any(usage.values()):
        concerns.append("reserved_name_or_prior_use")
    if any(v["hits"] for v in extra.values()):
        concerns.append("prior_source_assignment_or_external_candidate_overlap")
    if any(prompt[role].get(kind, 0) for role in PROMPT_ROLES.values() for kind in HASH_TYPES):
        concerns.append("stored_llm_input_or_demonstration_fingerprint_overlap")
    report.update(admissible=not concerns, within_batch=within, previous_diagnostics=prior,
                  prepublication_identifier_hits=names["contract_name_hits"], registered_usage=usage,
                  extra_ledgers=extra, llm_message_fingerprints=prompt)
    return report
