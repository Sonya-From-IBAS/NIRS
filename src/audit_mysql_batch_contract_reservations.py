"""Screen pre-generation contract names against registered metadata in a read-only snapshot."""
import argparse
import csv
import json
import re
from collections import Counter

from mysql_diagnostic_reserve_inventory import _release_roles
from mysql_study_training_features import training_contracts
from mysql_superviz_registry import install_snapshot
from storage import ROOT, Storage, file_hash
from train_mysql_grouped import as_json


DESIGN = ROOT / "data/scenarios/mysql_diagnostic_batch_v1/contracts.json"
OUTPUT = ROOT / "results/mysql_diagnostic_batch_plan_v1/contract_reservations.json"

# Include native, nested legacy and study representations. SQL, bindings, features,
# ground-truth labels and predictions are outside the scope of this name screen.
SCOPES = {
    "mysql_memberships": """SELECT concat_ws(' / ', r.domain, r.family, r.source_id, r.operation_id,
        r.metadata->>'source_operation_id', r.metadata->>'component', r.metadata#>>'{observation,group}',
        r.metadata#>>'{context,operation}', r.metadata#>>'{context,application}',
        r.metadata#>>'{source_metadata,context,operation}', r.metadata#>>'{source_metadata,context,application}',
        r.metadata#>>'{source_metadata,observation,group}', r.metadata#>>'{study_reference,application}',
        r.metadata#>>'{study_reference,family}', r.metadata#>>'{study_reference,group}',
        r.metadata#>>'{diagnostic_reference,family}') AS names FROM nirs.mysql_records r""",
    "mysql_operation_catalog": """SELECT concat_ws(' / ', operation_id, provenance->>'application',
        provenance->>'operation', provenance->>'family', provenance->>'source_id') AS names
        FROM nirs.mysql_operations""",
    "mysql_source_catalog": """SELECT concat_ws(' / ', source_id, provenance->>'application',
        provenance->>'domain', provenance->>'dataset', provenance->>'release') AS names
        FROM nirs.mysql_sources""",
    "archived_observations": """SELECT concat_ws(' / ', context_json#>>'{application_operation,value,operation_id}',
        grouping_json->>'group_id', grouping_json->>'scenario_id', grouping_json->>'template_id',
        grouping_json->>'campaign_id') AS names FROM nirs.observations""",
    "archived_source_versions": """SELECT source_id AS names FROM nirs.source_versions""",
}


def audit_contracts(conn, contracts):
    roles = _release_roles(conn)
    if not contracts:
        raise ValueError("Missing diagnostic reservations")
    patterns = {}
    seen = set()
    for contract in contracts:
        names = [contract[k] for k in ("family", "application", "operation")]
        if (any(not isinstance(n, str) or not re.fullmatch(r"[a-zA-Z0-9_]+", n) for n in names)
                or len({n.lower() for n in names}) != len(names) or any(n.lower() in seen for n in names)):
            raise ValueError("Expected distinct ASCII registry identifiers")
        seen.update(n.lower() for n in names)
        patterns[contract["family"]] = "(^|[^[:alnum:]_])(" + "|".join(names) + ")([^[:alnum:]_]|$)"

    totals = {}
    hits = {family:{} for family in patterns}
    for scope, projection in SCOPES.items():
        # All SQL fragments are fixed here. Each case-insensitive name pattern is a bind value.
        columns = ", ".join(f"count(*) FILTER (WHERE names ~* %s) AS hit_{i}" for i in range(len(patterns)))
        row = conn.execute(f"SELECT count(*) AS n, {columns} FROM ({projection}) namescope",
                           tuple(patterns.values())).fetchone()
        totals[scope] = row["n"]
        for i, family in enumerate(patterns):
            hits[family][scope] = row[f"hit_{i}"]
    role_counts = Counter()
    for counts in roles.values():
        role_counts.update(counts)
    if sum(role_counts.values()) != totals["mysql_memberships"]:
        raise ValueError("MySQL release and membership census disagree")
    archive = conn.execute("""SELECT count(*) FILTER (WHERE operation IS NOT NULL) AS rows_with_named_operation,
        count(DISTINCT operation) AS distinct_named_operations FROM
        (SELECT nullif(context_json#>>'{application_operation,value,operation_id}', '') AS operation
         FROM nirs.observations) s""").fetchone()
    catalog = conn.execute("""SELECT count(*) FILTER (WHERE nullif(provenance->>'operation','') IS NOT NULL)
        AS rows_with_named_operation, count(DISTINCT (provenance->>'application',provenance->>'operation'))
        FILTER (WHERE nullif(provenance->>'operation','') IS NOT NULL AND nullif(provenance->>'application','') IS NOT NULL)
        AS distinct_named_application_routes FROM nirs.mysql_operations""").fetchone()
    return dict(release_count=len(roles), release_role_memberships=roles, counts_by_role=dict(role_counts),
                scope_counts=totals, explicit_archived_operation_coverage=archive, explicit_mysql_catalog_coverage=catalog,
                contract_name_hits=hits, clear=not any(sum(counts.values()) for counts in hits.values()))


def audit():
    contracts = json.loads(DESIGN.read_bytes())["contracts"]
    with Storage().connect() as conn:
        conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
        report = audit_contracts(conn, contracts)
    return dict(design_sha256=file_hash(DESIGN), reference_training_rules=reference_rules(), screened_identifiers=[
        {k:contract[k] for k in ("family", "application", "operation")} for contract in contracts
    ], **report, scope="Counts explicit identifier matches (case-insensitive, including delimited group names). "
            "The same event may have memberships in multiple releases. Unnamed archive operations cannot "
            "establish or rule out semantic reuse; evaluate policy definitions separately. Event-level "
            "lineage and SQL/template fingerprints require the generated records.")


def reference_rules():
    directory = ROOT / "results/mysql_study_cause_sources"
    operations = directory / "operations.csv"
    summary = json.loads((directory / "summary.json").read_bytes())
    if file_hash(operations) != summary["operations_sha256"]:
        raise ValueError("Reference training operation evidence has changed")
    catalog = training_contracts()
    seen = set()
    rule_counts = {}
    with operations.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            key = row["application"], row["operation"], int(row["version"])
            if key in seen or key not in catalog or catalog[key]["source"] != row["policy_object_source"]:
                raise ValueError("Reference operation is repeated, unknown or has a different policy channel")
            seen.add(key)
            counts = rule_counts.setdefault(catalog[key]["rule"], dict(operations=0, events=0))
            counts["operations"] += 1
            counts["events"] += int(row["events"])
    events = sum(row["events"] for row in rule_counts.values())
    if seen != set(catalog) or len(seen) != summary["operations"] or events != summary["totals"]["events"]:
        raise ValueError("Incomplete coverage of the reference training catalog")
    return dict(release=summary["train_release"], operations_sha256=summary["operations_sha256"],
                operations=len(seen), events=events, by_rule=rule_counts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", action="store_true", help="freeze the aggregate result or verify the stored copy")
    args = parser.parse_args()
    report = audit()
    if args.save:
        OUTPUT.parent.mkdir(parents=True, exist_ok=True)
        install_snapshot(OUTPUT, as_json(report))
    print(json.dumps({k:report[k] for k in ("clear", "release_count", "scope_counts", "contract_name_hits")}))
    raise SystemExit(0 if report["clear"] else 1)
