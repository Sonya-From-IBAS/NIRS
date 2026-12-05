"""Verify isolation of predeclared diagnostic trios using metadata and SQL fingerprints."""
import json
from collections import Counter, defaultdict

from audit_mysql_batch_contract_reservations import audit_contracts
from audit_mysql_p10_isolation import _signature_hits, audit_registered_history
from check_mysql_reference_study_plan import DESIGN as STUDY, check as check_study
from check_mysql_study_validation_split import GROUPED, _contract_checks, _keys, _record
from mysql_batch_reservation import FIELDS, MANIFEST, load_reserved_keys
from mysql_diagnostic_reserve_inventory import _diagnostic_admissions, _release_roles, _table
from prepare_mysql_joint_split import read_csv, signatures
from storage import ROOT, Storage, file_hash


VERSION = "mysql-diagnostic-o13-v1"
DESIGN = MANIFEST.with_name("o13_candidate.json")
FORMS = MANIFEST.with_name("o13_read_forms.json")
PRIOR = ("p10", "e09", "e08_p12")
LABELS = ("legit", "sqli", "exfiltration", "privilege", "obfuscated")
PROMPT_ROLES = {
    "Classify these observations. Return only JSON.": "inputs",
    "Labeled training examples (not items to classify):": "demonstrations",
}


def _trios(events, members, catalog):
    forms = {f["id"]: f for f in catalog["forms"]}
    groups = defaultdict(list)
    if len(events) != 18 or len({r["id"] for r in members}) != 18:
        raise ValueError("Expected 18 unique diagnostic observations")
    for event, member in zip(events, members, strict=True):
        form = forms[member["form"]]
        if (member["level"] != form["difficulty"] or event["input"]["template"] != form["sql"]
                or not member["pair"]):
            raise ValueError("Trio is outside the frozen form catalog")
        groups[member["pair"]].append(member)
    by_level = Counter()
    distinct_sql = set()
    for trio in groups.values():
        if (len(trio) != 3 or len({r["sql_sha"] for r in trio}) != 1
                or len({r["form"] for r in trio}) != 1):
            raise ValueError("Expected a single bound SQL and form for each matched trio")
        distinct_sql.add(trio[0]["sql_sha"])
        by_level[trio[0]["level"]] += 1
    if by_level != {"easy": 2, "medium": 2, "hard": 2} or len(distinct_sql) != len(groups):
        raise ValueError("Expected two distinct trios per level and no repeated bound SQL across trios")
    return {"trios_by_level": dict(by_level), "distinct_bound_sql": len(distinct_sql),
            "distinct_template_shapes": len({r["template_shape"] for r in members})}


def _prompt_texts(specification):
    """Parse only the project-issued user message envelopes, keeping examples separate."""
    seen_roles = set()
    for message in specification["messages"]:
        if message["role"] != "user":
            continue
        prefix, newline, data = message["content"].partition("\n")
        role = PROMPT_ROLES.get(prefix)
        if not newline or role is None or role in seen_roles:
            raise ValueError("Unrecognized or repeated LLM observation envelope")
        seen_roles.add(role)
        items = json.loads(data)
        ids = specification["ordered_observation_ids" if role == "inputs" else "few_shot_observation_ids"]
        if not isinstance(items, list) or not items or not isinstance(ids, list) or len(items) != len(ids):
            raise ValueError("LLM input or demonstration manifest differs from the stored message")
        for item in items:
            observation = item if role == "inputs" else item["observation"]
            query = observation["sql"]
            if not isinstance(query, str) or not query:
                raise ValueError("LLM observation has no recorded SQL text")
            yield role, query
            context = observation["context"]
            if not isinstance(context, dict):
                raise ValueError("Unexpected LLM context representation")
            # The current registered prompts have no SQL template. Include explicitly
            # recorded application-operation / context templates if such prompts occur.
            operation = context.get("application_operation", {}).get("value") or {}
            for template in (context.get("sql_template", {}).get("value"),
                             operation.get("template"), operation.get("sql_template")):
                if template is not None:
                    if not isinstance(template, str):
                        raise ValueError("Unexpected LLM template representation")
                    yield role, template
    expected = {"inputs", "demonstrations"} if specification["few_shot_observation_ids"] else {"inputs"}
    if seen_roles != expected:
        raise ValueError("A registered request is missing its input or demonstration envelope")


def _prompt_screen(conn, keys):
    counts = {role: Counter() for role in PROMPT_ROLES.values()}
    requests = 0
    for row in conn.execute("""SELECT jsonb_build_object('messages',specification->'messages',
            'ordered_observation_ids',specification->'ordered_observation_ids',
            'few_shot_observation_ids',specification->'few_shot_observation_ids') AS prompt
            FROM nirs.llm_requests"""):
        requests += 1
        for role, query in _prompt_texts(row["prompt"]):
            counts[role]["texts"] += 1
            counts[role].update(_signature_hits(signatures(query), keys))
    return {"requests": requests, **{k: dict(v) for k,v in counts.items()}}


def _extra_ledgers(keys, catalog):
    paths = {r["path"]:r for r in catalog["precollection_screen"]["checked_ledgers"]}
    roles = "results/mysql_superviz_split/source_roles.csv.gz"
    crosswalk = "results/mysql_admission/masking_crosswalk.csv"
    candidates = "results/mysql_admission/independent/candidate_ids.csv"
    reports = {}
    for name in (roles, crosswalk, candidates):
        path = ROOT / name
        checksum = file_hash(path)
        rows = read_csv(path)
        if name != candidates and (paths[name]["file_sha256"] != checksum or paths[name]["rows"] != len(rows)):
            raise ValueError("Previously screened source ledger changed")
        hits = 0
        for row in rows:
            hits += (row["sql_sha"] in keys["sha"] or row.get("template_sha") in keys["sha"]
                     or row.get("id") in keys["lineage"] or row.get("source_occurrence") in keys["lineage"]
                     or row.get("component") in keys["component"])
        reports[name] = dict(rows=len(rows), hits=hits, sha256=checksum)
    return reports


def audit_isolation(events, store=None, *, design_path=DESIGN, forms_path=FORMS, version=VERSION, prior_batches=PRIOR):
    store = store or Storage()
    contract = json.loads(design_path.read_bytes())
    catalog = json.loads(forms_path.read_bytes())
    members = [_record(event, event["reference"]) for event in events]
    keys = _keys(members)
    keys["scenario_sources"] = {r["reference"]["source"] for r in events}
    within = _trios(events, members, catalog)
    reserved = load_reserved_keys()
    if (any(contract[k] != catalog[k] or (k, contract[k].casefold()) not in reserved for k in FIELDS)
            or contract["intended_role"] != "diagnostic" or keys["family"] != {contract["family"]}
            or keys["operation"] != {(contract["application"],contract["operation"])}
            or len(keys["component"]) != 1 or len(keys["scenario_sources"]) != 1):
        raise ValueError("Membership is outside the registered diagnostic boundary")

    working = GROUPED / "members.csv.gz"
    if file_hash(working) != json.loads((GROUPED / "audit.json").read_bytes())["membership_artifact"]:
        raise ValueError("Changed working membership ledger")
    study = json.loads(STUDY.read_bytes())
    checked_study = check_study(study)
    try:
        checked_catalogs = _contract_checks(keys, read_csv(working))
    except ValueError as exc:
        checked_catalogs = {"requires_review": str(exc)}
    working_quotas = [q for q in _table("quotas", "\t") if q["role"] != "diagnostic"]
    working_hits = sum(q["family"] in keys["family"] or bool(set(q["applications"].split(",")) & keys["application"])
                       for q in working_quotas)
    designs = dict(catalogs=checked_catalogs, study=checked_study, design_sha256=file_hash(design_path),
                   forms_sha256=file_hash(forms_path), working_definition_or_family_hits=working_hits + sum(
                       contract["family"] in families for families in study["train_families"].values()),
                   heldout_application_or_operation_hits=sum(r["application"] == contract["application"] or
                       contract["operation"] in (r["report_operation"],r["entitlement_operation"])
                       for r in study["heldout_families"]))
    report = audit_registered_history(events, members, keys, designs, store, version)
    extra = _extra_ledgers(keys, catalog)
    with store.connect() as conn:
        conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
        names = audit_contracts(conn, [contract])
        roles = _release_roles(conn)
        if sorted(roles) != report["release_ids"]:
            raise ValueError("Release inventory changed during trio screening")
        prior, _ = _diagnostic_admissions(conn, roles, LABELS)
        prompt = _prompt_screen(conn, keys)
    for suffix in prior_batches:
        source = json.loads((ROOT / f"results/mysql_diagnostic_{suffix}_v1/admission.json").read_bytes())
        spec = source["spec"]
        if (source["status"] != "admitted" or prior.get(spec["release"], {}).get("membership_sha256")
                != spec["membership_sha256"]):
            raise ValueError("Earlier diagnostic admission differs from registered memberships")
    if prompt["requests"] != report["historical_usage"]["registered_requests"]:
        raise ValueError("LLM request inventory changed during trio screening")
    if any(v["hits"] for v in extra.values()):
        report["reasons"].append("prior_source_assignment_or_external_candidate_overlap")
    if not names["clear"]:
        report["reasons"].append("reserved_identifiers_already_used")
    if any(prompt[role].get(kind, 0) for role in PROMPT_ROLES.values() for kind in ("sha", "lex", "shape")):
        report["reasons"].append("stored_llm_input_or_demonstration_fingerprint_overlap")
    report.update(admissible=not report["reasons"], within_family=within, previous_diagnostics=prior,
                  prepublication_identifier_hits=names["contract_name_hits"], extra_ledgers=extra,
                  llm_message_fingerprints=prompt)
    return report
