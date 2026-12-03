"""Blind admission checks for the single, predeclared P10 application group."""
import csv
import json
from collections import Counter, defaultdict

from check_mysql_study_validation_split import ADMISSION, GROUPED, _contract_checks, _keys, _record
from data_audit import TOKEN, tokens
from mysql_superviz_registry import _bookstore
from prepare_mysql_joint_split import HASH_TYPES, read_csv, signatures
from storage import ROOT, Storage, file_hash


VERSION = "mysql-diagnostic-p10-v1"
PUBLIC = GROUPED / "superviz_members.csv.gz"
DIMENSIONS = ("lineage", "pair", "component", "family", "application", "operation", "campaign", *HASH_TYPES)


def _intersections(new, old):
    return {k:len(new[k] & old[k]) for k in DIMENSIONS}


def _signature_hits(values, keys):
    return {kind:int(value in keys[kind]) for kind,value in zip(HASH_TYPES, values, strict=True)}


def _integer_slots(template):
    slots = [m for m in TOKEN.finditer(template) if m.group() == "?"]
    def adjacent_to_value(position):
        return (0 <= position < len(template)
                and (template[position].isalnum() or template[position] in "_.$"))
    return len(slots) == template.count("?") and all(
        not adjacent_to_value(m.start()-1) and not adjacent_to_value(m.end()) for m in slots)


def _designs(keys):
    quota_path = ROOT / "data/scenarios/mysql_split_plan/family_quotas.tsv"
    study_path = ROOT / "data/scenarios/mysql_reference_study_v1/design.json"
    passport_path = ROOT / "data/scenarios/mysql_pilot/diagnostic_reservations.json"
    members_path = GROUPED / "members.csv.gz"
    with quota_path.open(encoding="utf-8-sig", newline="") as stream:
        plans = list(csv.DictReader(stream, delimiter="\t"))
    working = [p for p in plans if p["role"] != "diagnostic"]
    reserved = [p for p in plans if p["family"] in keys["family"] and p["role"] == "diagnostic"]
    spec = json.loads(passport_path.read_bytes())["applications"]
    applications = {p["application"] for p in spec if p["catalog_family"] in keys["family"]}
    if len(reserved) != 1 or keys["application"] != applications:
        raise ValueError("Events do not match their original diagnostic reservation")
    study = json.loads(study_path.read_bytes())
    heldout = study["heldout_families"]
    collisions = sum(p["family"] in keys["family"] or bool(set(p["applications"].split(",")) & applications)
                     or p["decision"] == reserved[0]["decision"] for p in working)
    held_overlap = sum(p["application"] in applications or any(
        (p["application"],p[k]) in keys["operation"] for k in ("entitlement_operation","report_operation"))
                       for p in heldout)
    digest = json.loads((GROUPED / "audit.json").read_bytes())["membership_artifact"]
    if file_hash(members_path) != digest:
        raise ValueError("Working role membership ledger changed")
    try:
        grammar = _contract_checks(keys, read_csv(members_path))
    except ValueError as exc:
        grammar = {"requires_review": str(exc)}
    return dict(working_rules=len(working), reference_study_heldout_contracts=len(heldout),
                working_definition_or_family_hits=collisions, heldout_application_or_operation_hits=held_overlap,
                catalogs=grammar, input_sha256={p.relative_to(ROOT).as_posix():file_hash(p)
                                                for p in (quota_path,study_path,passport_path,members_path)})


def _ledgers(new):
    audit = json.loads((GROUPED / "audit.json").read_bytes())
    exacts, reports = set(), {}
    for path, checksum in ((ADMISSION, audit["historical_registry_sha256"]),
                           (PUBLIC, audit["public_membership_artifact"])):
        if file_hash(path) != checksum:
            raise ValueError(f"Historical fingerprint ledger has changed: {path.name}")
        rows = read_csv(path)
        keys = _keys(rows)
        reports[path.relative_to(ROOT).as_posix()] = dict(sha256=checksum, rows=len(rows),
                                                          shared=_intersections(new, keys))
        exacts.update(row["sql_sha"] for row in rows)
    return exacts, reports


def _mysql(conn, keys, ledger_exacts, excluded_release):
    # Catalog text is the declared operation template. No observed SQL, bindings, policy,
    # label, or prediction is fetched. Include a rule baseline where ? is bound to an integer.
    templates = {}
    hits = Counter()
    for item in conn.execute("""SELECT DISTINCT template_sql FROM nirs.mysql_operations WHERE release_id<>%s""",
                             (excluded_release,)):
        template = item["template_sql"]
        sig = signatures(template)
        hits.update(_signature_hits(sig, keys))
        templates[sig[0]] = signatures(template.replace("?", "137")) if _integer_slots(template) else None

    identities = sorted(keys["lineage"] | keys["pair"] | keys["component"])
    apps, families = sorted(keys["application"]), sorted(keys["family"])
    ops = sorted({op for _,op in keys["operation"]})
    # The SQL-side reconstruction proves each uncovered observation was an exact substitution
    # of nonnegative integer bindings. Hence the neutral integer has the same two normalized
    # signatures. Never infer this solely from the presence of a template or parameter array.
    rows = conn.execute("""SELECT r.release_id,r.data_role,r.sql_sha256 AS sql_hash,
        r.sql_sha256=encode(sha256(convert_to(r.sql_text,'UTF8')),'hex') AS verified_sql,
        encode(sha256(convert_to(o.template_sql,'UTF8')),'hex') AS template_hash,
        CASE WHEN jsonb_typeof(r.parameters)='array' AND o.template_sql IS NOT NULL THEN
          (SELECT count(*)=jsonb_array_length(r.parameters)+1
            AND bool_and(i>jsonb_array_length(r.parameters) OR
                 (jsonb_typeof(r.parameters->(i::int-1))='number' AND r.parameters->>(i::int-1) ~ '^[0-9]+$'))
            AND string_agg(piece || coalesce(r.parameters->>(i::int-1),''),'' ORDER BY i)=r.sql_text
           FROM unnest(string_to_array(o.template_sql,'?')) WITH ORDINALITY t(piece,i))
         ELSE false END AS int_replay,
        ARRAY[r.record_id,r.metadata->>'allocation_anchor',r.metadata->>'component',
           r.metadata#>>'{observation,id}',r.metadata#>>'{observation,pair}',r.metadata#>>'{observation,group}',
           r.metadata#>>'{observation,reference,parent_id}',r.metadata#>>'{source_metadata,observation,pair}',
           r.metadata#>>'{source_metadata,observation,reference,parent_id}',r.metadata#>>'{study_reference,id}',
           r.metadata#>>'{study_reference,pair}',r.metadata#>>'{study_reference,group}',
           r.metadata#>>'{study_reference,source_id}',r.metadata#>>'{study_reference,input_source_id}',
           r.metadata#>>'{study_reference,source_parent_id}',r.metadata#>>'{policy_pilot,parent_id}',
           r.metadata#>>'{diagnostic_reference,parent_id}',r.metadata#>>'{diagnostic_reference,pair}'] && %s AS lineage_hit,
        (lower(r.domain)=ANY(%s) OR lower(o.provenance->>'application')=ANY(%s)
           OR r.family=ANY(%s) OR r.metadata#>>'{study_reference,family}'=ANY(%s)
           OR lower(o.provenance->>'operation')=ANY(%s) OR r.source_id=ANY(%s)) AS contract_hit
        FROM nirs.mysql_records r LEFT JOIN nirs.mysql_operations o USING(release_id,operation_id)
        WHERE r.release_id<>%s""", (identities,apps,apps,families,families,ops,sorted(keys["scenario_sources"]),
                                   excluded_release))
    roles = defaultdict(Counter)
    for row in rows:
        if not row["verified_sql"]:
            raise ValueError("A stored MySQL event differs from its registered digest")
        counts = roles[row["release_id"],row["data_role"]]
        counts["rows"] += 1
        counts["lineage_hits"] += bool(row["lineage_hit"])
        counts["contract_hits"] += bool(row["contract_hit"])
        counts["exact_hits"] += row["sql_hash"] in keys["sha"]
        if row["sql_hash"] in ledger_exacts:
            counts["published_fingerprints"] += 1
        elif row["int_replay"] and templates[row["template_hash"]] is not None:
            counts["verified_integer_replay"] += 1
            for kind, value in zip(HASH_TYPES[1:], templates[row["template_hash"]][1:], strict=True):
                counts[kind + "_hits"] += value in keys[kind]
        else:
            counts["unverified_normalization"] += 1
    fields = ("rows", "published_fingerprints", "verified_integer_replay", "unverified_normalization",
              "lineage_hits", "contract_hits", "exact_hits", "lex_hits", "shape_hits")
    return dict(templates=len(templates), template_hits=dict(hits), by_release_and_role=[
        dict(release=release, role=role, **{k:counts[k] for k in fields})
        for (release,role),counts in sorted(roles.items())])


def _archive(conn, events, keys):
    # Every form in this frozen cohort has literal dot operators (qualified column names).
    # Both project normalizers preserve those operators. Fewer raw dots cannot produce the
    # same normalized string. The filtered public/archival texts are consumed only by the
    # established fingerprint functions. They never enter reports or model inputs.
    min_dots = min(sum(value == "." for _,value in tokens(r["input"][k])) for r in events for k in ("sql","template"))
    counts = conn.execute("""SELECT count(*) AS rows,
        count(*) FILTER (WHERE observation_id=ANY(%s) OR sql_sha256=ANY(%s)) AS exact_or_id_hits,
        count(*) FILTER (WHERE nullif(grouping_json->>'template_id','') IS NOT NULL) AS rows_with_template_group_id,
        count(*) FILTER (WHERE grouping_json->>'scenario_id'=ANY(%s) OR grouping_json->>'group_id'=ANY(%s)
           OR (grouping_json->'parent_observation_ids') ?| %s
           OR lower(context_json#>>'{application_operation,value,operation_id}')=ANY(%s)) AS lineage_or_operation_hits
        FROM nirs.observations""", (sorted(keys["lineage"]),sorted(keys["sha"]),sorted(keys["pair"]),
            sorted(keys["component"]),sorted(keys["lineage"]),sorted({op for _,op in keys["operation"]}))).fetchone()
    hits, candidates = Counter(), 0
    with conn.cursor(name="p10_archived_fingerprints") as cur:
        cur.execute("""SELECT DISTINCT sql_text FROM nirs.observations
            WHERE length(sql_text)-length(replace(sql_text,'.','')) >= %s""", (min_dots,))
        for row in cur:
            hits.update(_signature_hits(signatures(row["sql_text"]), keys))
            candidates += 1
    explicit = conn.execute("""SELECT DISTINCT unnest(ARRAY[context_json#>>'{sql_template,value}',
        context_json#>>'{application_operation,value,template}',context_json#>>'{application_operation,value,sql_template}'])
        AS template FROM nirs.observations WHERE context_json ? 'sql_template'
        OR (context_json#>'{application_operation,value}') ?| ARRAY['template','sql_template']""")
    explicit_n = 0
    for row in explicit:
        if row["template"]:
            hits.update(_signature_hits(signatures(row["template"]), keys))
            explicit_n += 1
    return dict(counts, normalized_hits=dict(hits), distinct_sql_fingerprinted=candidates,
                distinct_explicit_context_templates_fingerprinted=explicit_n, necessary_dot_tokens=min_dots)


def audit_isolation(events, store=None, *, excluded_release=VERSION):
    members = [_record(row,row["reference"]) for row in events]
    new = _keys(members)
    new["scenario_sources"] = {row["reference"]["source"] for row in events}
    if len(events) != 12 or len(new["lineage"]) != 12 or len(new["component"]) != 1 or len(new["pair"]) != 6:
        raise ValueError("Expected 12 de novo observations in six pairs and one connected diagnostic group")
    return audit_registered_history(events, members, new, _designs(new), store, excluded_release)


def audit_registered_history(events, members, new, designs, store, excluded_release):
    exacts, ledgers = _ledgers(new)
    bookstore = _bookstore(members)
    with (store or Storage()).connect() as conn:
        conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
        versions = [r["release_id"] for r in conn.execute(
            "SELECT release_id FROM nirs.mysql_releases WHERE release_id<>%s ORDER BY release_id COLLATE \"C\"",
            (excluded_release,))]
        mysql = _mysql(conn, new, exacts, excluded_release)
        archive = _archive(conn, events, new)
        ids = sorted(new["lineage"])
        usage = conn.execute("""SELECT count(*) AS registered_requests,
            count(*) FILTER (WHERE (specification->'ordered_observation_ids') ?| %s
                OR (specification->'few_shot_observation_ids') ?| %s) AS llm_requests_with_ids,
            (SELECT count(*) FROM nirs.predictions JOIN nirs.experiment_runs USING(run_id,dataset_version_id)
                WHERE method ILIKE 'regex%%' AND observation_id=ANY(%s)) AS regex_evaluations_with_ids
            FROM nirs.llm_requests""", (ids,ids,ids)).fetchone()
    concerns = []
    if any(any(r["shared"].values()) for r in ledgers.values()):
        concerns.append("historical_fingerprint_or_group_overlap")
    if designs["working_definition_or_family_hits"] or designs["heldout_application_or_operation_hits"] or (
            "requires_review" in designs["catalogs"]):
        concerns.append("working_design_or_preparation_pilot_overlap")
    if any(mysql["template_hits"].values()) or any(any(r[k] for k in
            ("lineage_hits","contract_hits","exact_hits","lex_hits","shape_hits")) for r in mysql["by_release_and_role"]):
        concerns.append("mysql_record_template_or_contract_overlap")
    if any(r["unverified_normalization"] for r in mysql["by_release_and_role"]):
        concerns.append("incomplete_registered_mysql_structural_coverage")
    if archive["exact_or_id_hits"] or archive["lineage_or_operation_hits"] or any(archive["normalized_hits"].values()):
        concerns.append("archived_observation_overlap")
    if bookstore["shared_ids"] or bookstore["shared_rendered_hashes_with_selected_sql_or_template"] or any(
            bookstore["shared_pilot_template_fingerprints"].values()):
        concerns.append("external_open_pilot_overlap")
    if usage["llm_requests_with_ids"] or usage["regex_evaluations_with_ids"]:
        concerns.append("prior_regex_or_llm_use")
    return dict(admissible=not concerns, reasons=concerns, release_ids=versions, published_ledgers=ledgers,
                mysql=mysql, archive=archive, historical_usage=usage, open_pilot=bookstore, designs=designs,
                scope="All local registered MySQL releases except this diagnostic release. Includes historical "
                      "observations, recorded Regex evaluations and LLM input/demo IDs. Unregistered manual examples "
                      "and undocumented use outside the project cannot be inventoried.")
