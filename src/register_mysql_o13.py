"""Verify and publish one isolated family of matched O13 diagnostic observations."""
from audit_mysql_o13_isolation import audit_isolation
from collect_mysql_o13 import collect
from freeze_mysql_o13 import COMMITMENT, DESIGN, FORMS, SOURCE, VERSION, registered_assignments
from mysql_diagnostic_publication import Allocation, DiagnosticBatch, publish_verified
from storage import ROOT
from verify_mysql_o13 import verify_events


def publish(store=None):
    assignments = registered_assignments(store)
    events, witnesses = collect(assignments)
    evidence = verify_events(events, witnesses, assignments)
    group = DiagnosticBatch(
        version=VERSION, design=COMMITMENT, entrypoint="register_mysql_o13.py",
        output=ROOT / "results/mysql_diagnostic_o13_v1",
        allocations={"O13": Allocation(SOURCE, "exfiltration", 6, additional_classes=("obfuscated",))},
        data_files=(DESIGN, FORMS, assignments),
        code_files=("freeze_mysql_o13.py", "collect_mysql_o13.py", "verify_mysql_o13.py",
                    "mysql_metrology_reference.py", "audit_mysql_o13_isolation.py",
                    "audit_mysql_p10_isolation.py", "audit_mysql_batch_contract_reservations.py",
                    "mysql_diagnostic_reserve_inventory.py", "mysql_batch_reservation.py",
                    "mysql_diagnostic_publication.py"),
    )
    return publish_verified(group, events, evidence, audit_isolation, store, witnesses=witnesses)


if __name__ == "__main__":
    report = publish()
    print(report["status"], report["admitted"])
    if report["status"] != "admitted":
        print(report["isolation"]["reasons"])
        raise SystemExit(1)
