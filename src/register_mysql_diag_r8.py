"""Verify, isolate and publish the eight-family prospective MySQL diagnostic study."""
from audit_mysql_diag_r8 import audit_isolation
from collect_mysql_diag_r8 import collect
from freeze_mysql_diag_r8 import BASE, COMMITMENT, DESIGN, GENERATORS, SCREEN, VERSION, contracts, registered_assignments, source
from mysql_diagnostic_publication import ContextAllocation, DiagnosticBatch, publish_verified
from storage import ROOT
from verify_mysql_diag_r8 import verify_events


def publish(store=None):
    schedule = registered_assignments(store)
    events, witnesses = collect(schedule)
    evidence = verify_events(events, witnesses, schedule)
    allocations = {c["family"]:ContextAllocation(source(c["family"]), c["base_class"], 18,
                                                  BASE[c["operation"]][1] * 3, 36) for c in contracts()}
    batch = DiagnosticBatch(
        version=VERSION, design=COMMITMENT, entrypoint="register_mysql_diag_r8.py",
        output=ROOT / "results/mysql_diagnostic_r8_v1", allocations=allocations,
        data_files=(DESIGN, SCREEN, schedule),
        code_files=(*GENERATORS, "verify_mysql_diag_r8.py", "screen_mysql_diag_r8.py", "audit_mysql_diag_r8.py",
                    "freeze_mysql_o13.py", "audit_mysql_o13_isolation.py", "audit_mysql_p10_isolation.py",
                    "audit_mysql_batch_contract_reservations.py", "check_mysql_study_validation_split.py",
                    "mysql_diagnostic_reserve_inventory.py", "mysql_batch_reservation.py",
                    "mysql_superviz_registry.py", "prepare_mysql_joint_split.py", "mysql_diagnostic_publication.py"),
    )
    return publish_verified(batch, events, evidence, audit_isolation, store, witnesses=witnesses)


if __name__ == "__main__":
    report = publish()
    print(report["status"], report["admitted"])
    if report["status"] != "admitted":
        print(report["isolation"]["reasons"])
        raise SystemExit(1)
