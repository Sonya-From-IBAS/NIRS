"""Freeze the closed payment-batch study before any observations are materialized."""
from freeze_mysql_o13 import DIRECTORY, create_assignments, json_bytes, read_assignments
from mysql_superviz_registry import install_snapshot
from storage import ROOT, Storage, file_hash


DESIGN = DIRECTORY / "o14_candidate.json"
FORMS = DIRECTORY / "o14_read_forms.json"
COMMITMENT = DIRECTORY / "o14_commitment.json"
PRIVATE = ROOT / ".local/mysql_diagnostic_o14/o14_assignments.json"
VERSION = "mysql-diagnostic-o14-v1"
SOURCE = "mysql-diagnostic-o14-scenario-v1"
GROUP = "diagnostic/payment_duty_registry/O14"


def registered_assignments(store=None):
    return read_assignments(COMMITMENT, DESIGN, FORMS, PRIVATE, VERSION, store)


def freeze():
    if COMMITMENT.is_file():
        registered_assignments()
        return
    # Hash both designs before creating private event identifiers.
    design_sha, forms_sha = file_hash(DESIGN), file_hash(FORMS)
    if not PRIVATE.is_file():
        PRIVATE.parent.mkdir(parents=True, exist_ok=True)
        schedule = create_assignments(forms=FORMS, family="O14", version=VERSION, source=SOURCE,
                                      group=GROUP, revision_binding="revision_no")
        install_snapshot(PRIVATE, json_bytes(schedule))
    stored = Storage().register_artifact(PRIVATE)
    if file_hash(PRIVATE) != stored:
        raise ValueError("Stored O14 schedule differs from the original")
    install_snapshot(COMMITMENT, json_bytes(dict(
        version=VERSION, role="diagnostic", group=GROUP, source=SOURCE, trios=6,
        trios_per_difficulty=2, events_per_trio=3, assignments_sha256=stored,
        design_sha256=design_sha, forms_sha256=forms_sha,
        design="One eligible appointment with a scheduled correction, one incompatible appointment with a component fault, and one incompatible appointment with a controlled discrepancy per trio.",
        coverage="For each SQL difficulty, one trio has predecision service evidence and one has only the snapshots.",
        reference_source="Separate frozen assignments, batch membership, authorship records and scoped completion witnesses from a prospective synthetic study.",
        scoring="Single diagnostic operation. No model predictions or selection during admission.",
    )))


if __name__ == "__main__":
    freeze()
    print("O14 assignment commitment verified.")
