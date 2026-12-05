"""Reconcile stage 4a contextual design reservations with registered record roles."""
import csv
import json
from collections import Counter

from mysql_batch_reservation import MANIFEST, load_reserved_contracts
from storage import ROOT, Storage, file_hash


FILES = {
    "reservation": "results/mysql_admission/independent/reservation.json",
    "contracts": "data/scenarios/mysql_pilot/diagnostic_reservations.json",
    "passports": "data/scenarios/mysql_pilot/passports.json",
    "quotas": "data/scenarios/mysql_split_plan/family_quotas.tsv",
    "form_audit": "results/mysql_admission/planned_groups.csv",
    "study_design": "data/scenarios/mysql_reference_study_v1/design.json",
    "historical_corpus": "data/scenarios/mysql_corpus_v1/manifest.json",
    "external_pilot": "results/mysql_external_pilot/summary.json",
}
NON_DIAGNOSTIC_ROLES = {
    "train", "validation", "test", "calibration", "opened_development", "opened_regression",
    "regression_400", "regression_1200", "unused_reservoir", "fresh_public_event",
}
DIAGNOSTIC_PURPOSE = "independent_mysql_diagnostic"


def _read(name):
    return json.loads((ROOT / FILES[name]).read_bytes())


def _table(name, delimiter):
    with (ROOT / FILES[name]).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream, delimiter=delimiter))


def _release_roles(connection):
    members = connection.execute("""SELECT v.release_id,r.data_role,v.specification->>'purpose' AS purpose,
        count(r.record_id) AS n
        FROM nirs.mysql_releases v LEFT JOIN nirs.mysql_records r USING(release_id)
        GROUP BY 1,2,3 ORDER BY 1,2""").fetchall()
    counts = {}
    for r in members:
        if ((r["data_role"] == "diagnostic") != (r["purpose"] == DIAGNOSTIC_PURPOSE)
                or r["data_role"] not in NON_DIAGNOSTIC_ROLES | {"diagnostic"}):
            raise ValueError(f"Unreviewed release/role requires census: {r['release_id']} / {r['data_role']}")
        counts.setdefault(r["release_id"], {})[r["data_role"]] = r["n"]
    return counts


def _check_manifest(spec, counts, membership, allowed_labels):
    if (spec.get("roles") != ["diagnostic"] or spec.get("dialect") not in {"mysql", "mysql-8.4"}
            or not counts or not set(counts) <= set(allowed_labels) or spec.get("counts") != counts
            or spec.get("rows") != sum(counts.values()) or set(spec.get("groups", [])) != set(membership["groups"])
            or not all(isinstance(g, str) and g for g in membership["groups"])
            or len(spec["groups"]) != len(membership["groups"]) or not membership["identities_valid"]
            or not spec.get("membership_sha256") or spec["membership_sha256"] != membership["seal"]):
        raise ValueError("Registered diagnostic manifest and current memberships disagree")


def _diagnostic_admissions(conn, role_counts, labels):
    diagnostic = sorted(release for release, counts in role_counts.items() if "diagnostic" in counts)
    if not diagnostic:
        return {}, Counter()
    conflicts = conn.execute("""WITH held AS (
            SELECT record_id,metadata->>'component' AS component,release_id FROM nirs.mysql_records
            WHERE release_id=ANY(%s))
        SELECT EXISTS (SELECT FROM nirs.mysql_active_release WHERE release_id=ANY(%s))
            OR EXISTS (SELECT FROM held h JOIN nirs.mysql_records r ON h.record_id=r.record_id
                       AND h.release_id<>r.release_id)
            OR EXISTS (SELECT FROM (SELECT DISTINCT release_id,component FROM held) h JOIN nirs.mysql_records r
                       ON h.component=r.metadata->>'component' AND h.release_id<>r.release_id)
            OR EXISTS (SELECT FROM held h JOIN nirs.dataset_members m ON m.observation_id=h.record_id)
            AS found""", (diagnostic, diagnostic)).fetchone()["found"]
    if conflicts:
        raise ValueError("A diagnostic event, group or release is not isolated")
    releases, total = {}, Counter()
    for version in diagnostic:
        spec = conn.execute("SELECT specification FROM nirs.mysql_releases WHERE release_id=%s",
                            (version,)).fetchone()["specification"]
        if spec.get("release") != version or spec.get("purpose") != DIAGNOSTIC_PURPOSE:
            raise ValueError("Diagnostic manifest identifies a different release or purpose")
        counts = {r["label"]: r["n"] for r in conn.execute("""SELECT metadata->>'primary_class' AS label,count(*) AS n
            FROM nirs.mysql_records WHERE release_id=%s AND data_role='diagnostic' GROUP BY 1""", (version,))}
        membership = conn.execute("""SELECT array_agg(DISTINCT metadata->>'component') AS groups,
            bool_and(record_id <> '' AND record_id !~ '[[:cntrl:]]' AND metadata->>'component' IS NOT NULL
                 AND metadata->>'component' !~ '[[:cntrl:]]' AND metadata->>'primary_class' IS NOT NULL
                 AND target=(metadata->>'primary_class'<>'legit')::integer) AS identities_valid,
            encode(sha256(convert_to(string_agg(record_id || chr(9) || (metadata->>'component') || chr(9) ||
                (metadata->>'primary_class'), chr(10) ORDER BY record_id COLLATE "C"),'UTF8')),'hex') AS seal
            FROM nirs.mysql_records WHERE release_id=%s AND data_role='diagnostic'""", (version,)).fetchone()
        _check_manifest(spec, counts, membership, labels)
        releases[version] = dict(counts=counts, groups=len(membership["groups"]), membership_sha256=membership["seal"])
        total.update(counts)
    return releases, total


def reserve_inventory(store=None):
    """Reconcile the original reservation with independently published diagnostic groups."""
    plan = _read("reservation")
    contracts = _read("contracts")["applications"]
    passports = _read("passports")
    forms = [p for p in passports if p["reservation"] == "diagnostic_reserved"]
    development = [p for p in passports if p["reservation"] == "development"]
    quotas = _table("quotas", "\t")
    families = {r["catalog_family"] for r in contracts}
    form_ids = {p["selector_family"] for p in forms}
    apps = sorted({r["application"] for r in contracts + forms})
    contract_ops = sorted({r["operation"] for r in contracts})
    selector_ops = sorted({p["operation"] for p in forms})
    if (contracts != plan["reserved_contracts"] or families != {r["family"] for r in quotas if r["role"] == "diagnostic"}
            or any(plan["accepted_per_class"].values())):
        raise ValueError("Reconcile the updated stage 4a admission ledger")
    batch = load_reserved_contracts()
    families.update(r["family"] for r in batch)
    apps = sorted(set(apps) | {r["application"] for r in batch})
    contract_ops = sorted(set(contract_ops) | {r["operation"] for r in batch})
    for q in quotas:
        if q["role"] != "diagnostic" and (q["family"] in families or set(q["applications"].split(",")) & set(apps)):
            raise ValueError("A diagnostic application or contract also occurs in the working split plan")
    study = _read("study_design")
    if (families & {f for values in study["train_families"].values() for f in values}
            or any(r["application"] in apps or r["report_operation"] in contract_ops
                   or r["entitlement_operation"] in contract_ops for r in study["heldout_families"])):
        raise ValueError("Diagnostic contract overlaps a reference study assignment")
    form_audit = [r for r in _table("form_audit", ",") if r["role"] == "diagnostic" and r["kind"] == "reserved_form"]
    if form_ids != {r["family"] for r in form_audit} or any(int(r["accepted_ids"]) for r in form_audit):
        raise ValueError("Reserved form inventory differs from the admission audit")
    familiar = {(p["operation"], p["policy_dimension"]) for p in development}
    passport_counts = Counter(p["id"].split("/")[0] for p in forms)
    with (store or Storage()).connect() as conn:
        conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
        role_counts = _release_roles(conn)
        admitted, accepted = _diagnostic_admissions(conn, role_counts, plan["target_per_class"])
        # Source applications are available either as domains or operation provenance.
        # Return only grouped counts, keeping raw SQL, feature inputs and event labels in PostgreSQL.
        matching = conn.execute("""SELECT r.release_id,r.data_role,r.metadata->>'primary_class' AS label,count(*) AS records
            FROM nirs.mysql_records r LEFT JOIN nirs.mysql_operations o USING(release_id,operation_id)
            WHERE r.domain=ANY(%s) OR o.provenance->>'application'=ANY(%s)
                OR o.provenance->>'operation'=ANY(%s) OR r.family=ANY(%s)
            GROUP BY 1,2,3 ORDER BY 1,2,3""", (apps, apps, contract_ops, sorted(families | form_ids))).fetchall()
        collisions = [r for r in matching if r["release_id"] not in admitted]
        reserved_events = Counter()
        for r in matching:
            if r["release_id"] in admitted:
                reserved_events[r["label"]] += r["records"]
        reused_ops = conn.execute("""SELECT o.provenance->>'application' AS application,
                o.provenance->>'operation' AS operation,r.data_role,count(DISTINCT r.record_id) AS distinct_record_ids
            FROM nirs.mysql_records r JOIN nirs.mysql_operations o USING(release_id,operation_id)
            WHERE o.provenance->>'operation'=ANY(%s)
            GROUP BY 1,2,3 ORDER BY 1,2,3""", (selector_ops,)).fetchall()
        previews = conn.execute("""SELECT v.name,v.specification->>'purpose' AS purpose,count(m.observation_id) AS rows
            FROM nirs.dataset_versions v LEFT JOIN nirs.dataset_members m USING(dataset_version_id)
            WHERE v.name ~* 'diagnos|independen|переобуч|диагност'
               OR (v.specification->>'purpose') ~* 'diagnos|independen|переобуч|диагност'
            GROUP BY 1,2 ORDER BY 1,2""").fetchall()
    if collisions or any(r["name"] != "Preview train-only diagnostic" or r["purpose"] != "preview_diagnostic" for r in previews):
        raise ValueError("Reserved records or a general diagnostic dataset require a separate membership audit")
    historical = _read("historical_corpus")
    if role_counts.get("mysql-context-corpus-v1") != {role:sum(v.values()) for role,v in historical["rows_by_class"].items()}:
        raise ValueError("Historical context corpus manifest differs from the database")
    external = _read("external_pilot")
    if external["admitted_independent_diagnostic"] or external["admitted_obfuscated"]:
        raise ValueError("Reconcile new admissions in the external pilot")
    return dict(
        accepted_per_class={k:accepted[k] for k in plan["target_per_class"]},
        synthetic_candidate_events_per_class={k:reserved_events[k] for k in plan["target_per_class"]},
        synthetic_candidate_scope="Materialized events of the named reserved applications, contracts or forms in registered MySQL releases.",
        reserved_contracts=contracts, batch_contracts_sha256=file_hash(MANIFEST),
        **({"o13_contract_sha256":file_hash(MANIFEST.with_name("o13_candidate.json"))} if admitted else {}),
        **({"o14_contract_sha256":file_hash(MANIFEST.with_name("o14_candidate.json"))}
           if "mysql-diagnostic-o14-v1" in admitted else {}),
        **({"r8_contract_sha256":file_hash(MANIFEST.with_name("r8_contracts.json"))}
           if "mysql-diagnostic-r8-v1" in admitted else {}),
        reserved_forms=dict(families=sorted(form_ids), passports_by_direction=dict(sorted(passport_counts.items())),
            application_names=sorted({p["application"] for p in forms}),
            passports_with_development_operation_and_policy_dimension=sum(
                (p["operation"], p["policy_dimension"]) in familiar for p in forms),
            historical_shape_audit={r["family"]:dict(shapes=int(r["shape_count"]),
                matching_rows=int(r["shape_overlap_rows"])) for r in form_audit}),
        historical_context=dict(excluded_release="mysql-context-corpus-v1", rows=historical["scored_rows"],
                                by_role_and_class=historical["rows_by_class"]),
        other_sources=dict(amnesia_bookstore=dict(controlled_counts=external["controlled_labels"],
            role=external["controlled_role"]),
            modsec_advlearn=dict(waf_input_pairs=external["modsec"]["pairs_with_content_evidence"],
                original_http_waf_sql_overlap=external["original_http_waf_sql_overlap"],
                admitted_obfuscated_mysql_events=external["admitted_obfuscated"])),
        database=dict(release_role_counts=role_counts, historical_general_datasets=previews,
                      **({"independent_diagnostic_releases":admitted} if admitted else {})),
        overlap=dict(reserved_application_contract_or_family=collisions, selector_operation_names_elsewhere=reused_ops,
                     structural_independence_of_future_events="pending actual event IDs, parentage and fingerprints"),
        inputs={name:dict(path=path, sha256=file_hash(ROOT / path)) for name,path in FILES.items()})
