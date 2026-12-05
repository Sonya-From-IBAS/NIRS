"""Verify and publish a closed diagnostic study of payment-batch appointments."""
from functools import partial

from audit_mysql_o13_isolation import PRIOR, audit_isolation
from collect_mysql_o14 import collect
from freeze_mysql_o14 import COMMITMENT, DESIGN, FORMS, SOURCE, VERSION, registered_assignments
from mysql_diagnostic_publication import Allocation, DiagnosticBatch, publish_verified
from storage import ROOT
from verify_mysql_o14 import verify_events


def publish(store=None):
    assignments = registered_assignments(store)
    events, witnesses = collect(assignments)
    evidence = verify_events(events, witnesses, assignments)
    isolate = partial(audit_isolation, design_path=DESIGN, forms_path=FORMS,
                      version=VERSION, prior_batches=(*PRIOR, "o13"))
    batch = DiagnosticBatch(
        version=VERSION, design=COMMITMENT, entrypoint="register_mysql_o14.py",
        output=ROOT / "results/mysql_diagnostic_o14_v1",
        allocations={"O14": Allocation(SOURCE, "privilege", 6, additional_classes=("obfuscated",))},
        data_files=(DESIGN, FORMS, assignments),
        code_files=("freeze_mysql_o14.py", "freeze_mysql_o13.py", "collect_mysql_o14.py",
                    "verify_mysql_o14.py", "verify_mysql_o13.py", "mysql_metrology_reference.py",
                    "audit_mysql_o13_isolation.py", "audit_mysql_p10_isolation.py",
                    "audit_mysql_batch_contract_reservations.py", "check_mysql_reference_study_plan.py",
                    "check_mysql_study_validation_split.py", "mysql_diagnostic_reserve_inventory.py",
                    "mysql_batch_reservation.py", "mysql_corpus_design.py", "mysql_superviz_registry.py",
                    "prepare_mysql_joint_split.py", "mysql_diagnostic_publication.py"),
    )
    return publish_verified(batch, events, evidence, isolate, store, witnesses=witnesses)


if __name__ == "__main__":
    report = publish()
    print(report["status"], report["admitted"])
    if report["status"] != "admitted":
        print(report["isolation"]["reasons"])
        raise SystemExit(1)
