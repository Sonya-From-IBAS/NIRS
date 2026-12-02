"""Publish the multiclass MySQL corpus with operation-matched Superviz26 training data."""
import json
from collections import Counter, defaultdict

from mysql_open_replays import historical_ids
from mysql_prepared_features import prepare_observation
from mysql_superviz_registry import write_registry
from prepare_mysql_joint_split import (
    ADMISSION, CONTEXT, CONTROLLED, CURRENT_VERSION, OLD_VERSION, PILOT,
    ROOT, Storage, attempt_sources, audit_groups, canonical, check_recorded_exposure,
    db_inventory, file_sha, publish, read_csv, report, sha, verify_context,
)
from select_superviz_training import QUOTA_PER_APP_LABEL, SEED, select_training


OUT = ROOT / "results/mysql_superviz_split"
OPEN_CONTROLS = {"authored_regression", "open_adventureworks", "open_ohr"}


def source_rows(connection, version, ids):
    return connection.execute("""
        SELECT r.record_id, r.domain, r.sql_text, r.parameters, r.parameter_origin,
               r.operation_id, r.metadata->'context' AS context, o.template_sql, o.parameter_types
        FROM nirs.mysql_records r JOIN nirs.mysql_operations o USING (release_id, operation_id)
        WHERE r.release_id=%s AND r.record_id=ANY(%s) ORDER BY r.record_id COLLATE "C"
        """, (version, sorted(ids)))


def prepare_inputs(connection, members):
    by_version = defaultdict(list)
    membership = {row["id"]: row for row in members}
    for row in members:
        by_version[row["source_version"]].append(row["id"])
    prepared = {}
    coverage = defaultdict(Counter)
    coverage_by_label = defaultdict(lambda: defaultdict(Counter))
    original_origins = defaultdict(Counter)
    slot_states = defaultdict(Counter)
    for version, ids in by_version.items():
        for row in source_rows(connection, version, ids):
            oid = row["record_id"]
            info = membership[oid]
            source = info["source"]
            observation = prepare_observation(row)
            binding = observation["bindings"]
            if len({len(binding[k]) for k in ("values", "slot_status", "parameter_contract")}) != 1:
                raise ValueError(f"Inconsistent slot count at {oid}")
            if source == "superviz26" and (row["parameters"] is not None or binding["supplied"]):
                raise ValueError("Superviz26 binding provenance changed")
            coverage[source][binding["status"]] += 1
            coverage_by_label[source][info["label"]][binding["status"]] += 1
            original_origins[source][row["parameter_origin"]] += 1
            slot_states[source].update(binding["slot_status"])
            prepared[oid] = observation
    if set(prepared) != set(membership):
        raise ValueError("Prepared rows and selected IDs differ")
    summary = dict(coverage=coverage, by_label=coverage_by_label, slot_states=slot_states,
                   original_parameter_origin=original_origins,
                   prepared_sha256=sha(canonical([(oid, sha(canonical(prepared[oid]))) for oid in sorted(prepared)])))
    return prepared, summary


def build(store):
    ledger_path = ADMISSION / "members.csv.gz"
    pin = json.loads((PILOT / "summary.json").read_bytes())["registered_overlap"]["ledger_sha256"]
    if file_sha(ledger_path) != pin:
        raise ValueError("Historical exposure ledger changed")
    ledger = read_csv(ledger_path)
    with store.connect() as connection:
        connection.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
        db_inventory(connection, ledger, asof_version=CURRENT_VERSION)
        verify_context(connection)
        selected = select_training([r for r in ledger if r["version"] == OLD_VERSION])
        members, overlaps, mapping = audit_groups(ledger, selected_ids=selected)
        evidence = report(ledger, members, mapping, overlaps)
        evidence["registered_exposure"] = check_recorded_exposure(connection, members, store, asof_version=CURRENT_VERSION)
        prepared, evidence["bindings"] = prepare_inputs(connection, members)
    source_rows_selected = [r for r in ledger if r["id"] in selected]
    applications = Counter(r["application"] for r in source_rows_selected)
    for entry in evidence["sql_sources"]:
        entry["selected_rows"] = applications[entry["application"]] if entry["source"] == "superviz26" else 0
        if entry["source"] in CONTROLLED:
            entry["eligibility"] = "authored_regression_only"
        elif entry["selected_rows"]:
            entry["eligibility"] = "original_train_only_for_selection"
        else:
            entry["eligibility"] = "outside_working_release"
    evidence.update(
        release=CURRENT_VERSION, dialect="mysql", historical_rows=len(ledger),
        membership_sha256=sha(canonical(members)),
        source_sha256=dict(historical_ledger=pin, context_manifest=file_sha(CONTEXT / "manifest.json"),
                           context_features=file_sha(CONTEXT / "feature_manifest.json"),
                           bookstore_members=file_sha(PILOT / "bookstore_members.csv")),
        sampling=dict(seed=SEED, per_application_per_label=QUOTA_PER_APP_LABEL,
                      original_train_only=True, distinct_sql=len({r["sql_sha"] for r in source_rows_selected}),
                      operations=len({(r["application"],r["operation"]) for r in source_rows_selected}),
                      attack_campaigns=len({(r["application"],r["campaign"]) for r in source_rows_selected if r["campaign"]})),
        amnesia=attempt_sources(),
    )
    evidence.update(write_registry(ledger, selected, OUT, store))
    return publish(store, members, evidence, version=CURRENT_VERSION, output=OUT, prepared=prepared,
                   code_file=ROOT / "src/prepare_mysql_superviz_release.py")


def load_open_control(role, store=None):
    """Read an explicitly named historical replay with the same preparation as working events."""
    if role not in OPEN_CONTROLS:
        raise ValueError("Choose a registered open regression control")
    store = store or Storage()
    with store.connect() as connection:
        release = connection.execute("SELECT specification FROM nirs.mysql_releases WHERE release_id=%s",
                                     (CURRENT_VERSION,)).fetchone()
        if not release:
            raise ValueError("Current release has not been published")
        audit = release["specification"]["audit"]
        registry = read_csv(store.get_artifact(audit["role_registry_artifact"]))
        selected = {r["id"]: r for r in registry if r["assigned_role"] == role}
        if not selected or len(selected) != audit["role_counts"][role]:
            raise ValueError("Open control differs from its manifest")
        if role != "authored_regression":
            replay = historical_ids(role)
            if not replay <= selected.keys():
                raise ValueError("Historical prediction IDs fall outside the open control")
            selected = {oid: selected[oid] for oid in replay}
        count = 0
        for row in source_rows(connection, OLD_VERSION, selected):
            record = selected[row["record_id"]]
            if sha(row["sql_text"]) != record["sql_sha"] or sha(row["template_sql"]) != record["template_sha"]:
                raise ValueError("Open control SQL or template no longer matches its frozen source")
            observation = prepare_observation(row)
            bindings = observation["bindings"]
            data = dict(sql=row["sql_text"], template=row["template_sql"], application=row["domain"],
                        operation=row["operation_id"], dialect="mysql", operation_version=None, actor_role=None,
                        policy=None, request=None, technical_permission=None, values=bindings["values"],
                        parameter_contract=bindings["parameter_contract"], parameter_origin=bindings["origin"],
                        parameter_status=bindings["status"], parameter_slot_status=bindings["slot_status"],
                        parameter_supplied=bindings["supplied"])
            yield dict(id=row["record_id"], input=data, features=observation["features"], group=record["component"],
                       target=record["label"], supported_tags=[record["label"]])
            count += 1
        if count != len(selected):
            raise ValueError("Open control contains missing source events")


if __name__ == "__main__":
    result = build(Storage())
    print(json.dumps({key:result[key] for key in ("release","stage","counts","db_verified_rows","missing")}, indent=2))
