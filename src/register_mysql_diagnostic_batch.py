"""Verify and publish the reserved E08/P12 observations as two complete diagnostic groups."""
import json

from audit_mysql_diagnostic_batch import DESIGN, RESERVATION_AUDIT, VERSION, audit_isolation
from mysql_diagnostic_publication import Allocation, DiagnosticBatch, publish_verified
from prepare_mysql_batch_e08 import build_events as build_e08
from prepare_mysql_batch_p12 import build_events as build_p12
from storage import ROOT
from verify_mysql_diagnostic_batch import verify_events_with_witnesses


OUT = ROOT / "results/mysql_diagnostic_e08_p12_v1"


def publish(store=None):
    design = json.loads(DESIGN.read_bytes())
    pairs = sum(design["pairs_per_contract_by_level"].values())
    allocations = {c["family"]:Allocation(f"mysql-diagnostic-{c['family'].lower()}-scenario-v1",
                                           c["violation_class"], pairs) for c in design["contracts"]}
    release = DiagnosticBatch(
        version=VERSION, allocations=allocations, design=DESIGN, output=OUT,
        entrypoint="register_mysql_diagnostic_batch.py",
        code_files=("prepare_mysql_batch_e08.py", "prepare_mysql_batch_p12.py", "verify_mysql_diagnostic_batch.py",
                    "audit_mysql_diagnostic_batch.py", "audit_mysql_p10_isolation.py", "mysql_diagnostic_publication.py",
                    "audit_mysql_batch_contract_reservations.py", "mysql_diagnostic_reserve_inventory.py"),
        data_files=(DESIGN.with_name("e08_forms.json"), DESIGN.with_name("p12_forms.json"), RESERVATION_AUDIT))
    events = build_e08() + build_p12()
    evidence, witnesses = verify_events_with_witnesses(events)
    return publish_verified(release, events, evidence, audit_isolation, store, witnesses=witnesses)


if __name__ == "__main__":
    report = publish()
    print(report["status"], report["admitted"])
    raise SystemExit(0 if report["status"] == "admitted" else 1)
