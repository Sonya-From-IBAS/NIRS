"""Screen the two pre-registered diagnostic operations before admitting any of their rows."""
import csv
import json
from collections import defaultdict

from audit_mysql_batch_contract_reservations import DESIGN, OUTPUT as RESERVATION_AUDIT, audit_contracts
from audit_mysql_p10_isolation import _intersections, audit_registered_history
from check_mysql_study_validation_split import GROUPED, _contract_checks, _keys, _record
from mysql_diagnostic_reserve_inventory import _diagnostic_admissions, _release_roles
from prepare_mysql_joint_split import read_csv
from storage import ROOT, Storage, file_hash


VERSION = "mysql-diagnostic-e08-p12-v1"


def _design_audit(keys, contracts, frozen):
    working = GROUPED / "members.csv.gz"
    if file_hash(working) != json.loads((GROUPED / "audit.json").read_bytes())["membership_artifact"]:
        raise ValueError("Working membership has changed")
    try:
        catalogs = _contract_checks(keys, read_csv(working))
    except ValueError as exc:
        catalogs = {"requires_review": str(exc)}
    identifiers = [{k: row[k] for k in ("family", "application", "operation")} for row in contracts]
    if (frozen["design_sha256"] != file_hash(DESIGN) or not frozen["clear"]
            or frozen["screened_identifiers"] != identifiers
            or keys["family"] != {c["family"] for c in contracts}
            or keys["operation"] != {(c["application"], c["operation"]) for c in contracts}):
        raise ValueError("Batch does not match the reviewed contracts")
    quotas_path = ROOT / "data/scenarios/mysql_split_plan/family_quotas.tsv"
    with quotas_path.open(encoding="utf-8-sig", newline="") as stream:
        working_hits = sum(r["role"] != "diagnostic" and bool(r["family"] in keys["family"]
                           or set(r["applications"].split(",")) & keys["application"])
                           for r in csv.DictReader(stream, delimiter="\t"))
    study_path = ROOT / "data/scenarios/mysql_reference_study_v1/design.json"
    study = json.loads(study_path.read_bytes())
    operations = {op for _, op in keys["operation"]}
    heldout_hits = sum(r["application"] in keys["application"] or r["report_operation"] in operations
                       or r["entitlement_operation"] in operations for r in study["heldout_families"])
    return dict(catalogs=catalogs, reservation_audit_sha256=file_hash(RESERVATION_AUDIT),
                working_definition_or_family_hits=working_hits, heldout_application_or_operation_hits=heldout_hits,
                reference_training_operations=frozen["reference_training_rules"]["operations"])


def compare_families(rows):
    by_family = defaultdict(list)
    for row in rows:
        by_family[row["family"]].append(row)
    if set(by_family) != {"E08", "P12"}:
        raise ValueError("Expected both diagnostic families")
    cross = _intersections(_keys(by_family["E08"]), _keys(by_family["P12"]))
    within = {}
    for family, members in by_family.items():
        exact_pairs = defaultdict(set)
        shapes = defaultdict(set)
        for row in members:
            exact_pairs[row["sql_sha"]].add(row["pair"])
            shapes[row["level"]].add(row["template_shape"])
        within[family] = dict(exact_sql_shared_between_pairs=sum(len(ids) > 1 for ids in exact_pairs.values()),
                              distinct_template_shapes=len({r["template_shape"] for r in members}),
                              template_shapes_by_level={level:len(values) for level,values in shapes.items()})
    return cross, within


def audit_isolation(events, store=None):
    store = store or Storage()
    members = [_record(row, row["reference"]) for row in events]
    keys = _keys(members)
    keys["scenario_sources"] = {r["reference"]["source"] for r in events}
    cross, within = compare_families(members)
    contracts = json.loads(DESIGN.read_bytes())["contracts"]
    frozen = json.loads(RESERVATION_AUDIT.read_bytes())
    designs = _design_audit(keys, contracts, frozen)
    report = audit_registered_history(events, members, keys, designs, store, VERSION)
    with store.connect() as conn:
        conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
        # Name coverage includes alternate ID fields and archive metadata that SQL hashes cannot see.
        names = audit_contracts(conn, contracts)
        roles = _release_roles(conn)
        old, _ = _diagnostic_admissions(conn, roles, ("legit","sqli","obfuscated","privilege","exfiltration"))
    if sorted(roles) != sorted(report["release_ids"]):
        raise ValueError("Release inventory changed during diagnostic screening")
    for family in ("p10", "e09"):
        prior = json.loads((ROOT / f"results/mysql_diagnostic_{family}_v1/admission.json").read_bytes())["spec"]
        if old.get(prior["release"], {}).get("membership_sha256") != prior["membership_sha256"]:
            raise ValueError(f"Historical diagnostic membership differs for {family}")
    if not names["clear"]:
        report["reasons"].append("reserved_identifiers_already_used")
    if any(cross.values()):
        report["reasons"].append("shared_group_lineage_or_fingerprint_between_families")
    if any(row["exact_sql_shared_between_pairs"] for row in within.values()):
        report["reasons"].append("same_sql_reused_outside_its_pair")
    if any(row["distinct_template_shapes"] < 10 or min(row["template_shapes_by_level"].values()) < 2
           for row in within.values()):
        report["reasons"].append("insufficient_structural_diversity_within_family")
    report.update(admissible=not report["reasons"], between_families=cross, within_family=within,
                  previous_diagnostics=old, prepublication_identifier_hits=names["contract_name_hits"])
    return report
