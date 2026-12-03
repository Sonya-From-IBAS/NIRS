"""Reconcile stage 4a contextual design reservations with registered record roles."""
import csv
import json
from collections import Counter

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


def _read(name):
    return json.loads((ROOT / FILES[name]).read_bytes())


def _table(name, delimiter):
    with (ROOT / FILES[name]).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream, delimiter=delimiter))


def _release_roles(connection):
    members = connection.execute("""SELECT v.release_id,r.data_role,count(r.record_id) AS n
        FROM nirs.mysql_releases v LEFT JOIN nirs.mysql_records r USING(release_id)
        GROUP BY 1,2 ORDER BY 1,2""").fetchall()
    counts = {}
    for r in members:
        if r["data_role"] not in NON_DIAGNOSTIC_ROLES:
            raise ValueError(f"Unreviewed release/role requires census: {r['release_id']} / {r['data_role']}")
        counts.setdefault(r["release_id"], {})[r["data_role"]] = r["n"]
    return counts


def reserve_inventory(store=None):
    """Metadata-only census. A changed admission ledger or reserved membership requires review."""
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
        # Source applications are available either as domains or operation provenance.
        # Aggregate across all roles without fetching SQL, feature inputs, predictions or labels.
        collisions = conn.execute("""SELECT r.release_id,r.data_role,count(*) AS records
            FROM nirs.mysql_records r LEFT JOIN nirs.mysql_operations o USING(release_id,operation_id)
            WHERE r.domain=ANY(%s) OR o.provenance->>'application'=ANY(%s)
                OR o.provenance->>'operation'=ANY(%s) OR r.family=ANY(%s)
            GROUP BY 1,2 ORDER BY 1,2""", (apps, apps, contract_ops, sorted(families | form_ids))).fetchall()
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
        accepted_per_class=plan["accepted_per_class"],
        synthetic_candidate_events_per_class={k:0 for k in plan["target_per_class"]},
        synthetic_candidate_scope="Materialized events of the named reserved applications, contracts or forms in registered MySQL releases.",
        reserved_contracts=contracts,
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
        database=dict(release_role_counts=role_counts, historical_general_datasets=previews),
        overlap=dict(reserved_application_contract_or_family=collisions, selector_operation_names_elsewhere=reused_ops,
                     structural_independence_of_future_events="pending actual event IDs, parentage and fingerprints"),
        inputs={name:dict(path=path, sha256=file_hash(ROOT / path)) for name,path in FILES.items()})
