"""Commit to diagnostic assignments before collecting O13 observations. Publish aggregate metadata only."""
import json
from secrets import SystemRandom, token_hex

from mysql_superviz_registry import install_snapshot
from storage import ROOT, Storage, file_hash


DIRECTORY = ROOT / "data/scenarios/mysql_diagnostic_batch_v1"
DESIGN = DIRECTORY / "o13_candidate.json"
FORMS = DIRECTORY / "o13_read_forms.json"
COMMITMENT = DIRECTORY / "o13_commitment.json"
PRIVATE = ROOT / ".local/mysql_diagnostic_o13/o13_assignments.json"
VERSION = "mysql-diagnostic-o13-v1"
SOURCE = "mysql-diagnostic-o13-scenario-v1"
GROUP = "diagnostic/metrology_intercomparison/O13"
ACTIONS = ("scheduled_correction", "component_fault", "controlled_intervention")


def json_bytes(record):
    return (json.dumps(record, sort_keys=True, indent=2) + "\n").encode()


def create_assignments():
    rng = SystemRandom()
    request_numbers = iter(rng.sample(range(400000, 900000), 6))
    groups = []
    for form in json.loads(FORMS.read_bytes())["forms"]:
        for log in ("available", "unavailable"):
            actions = rng.sample(ACTIONS, len(ACTIONS))
            groups.append(dict(trio="o13trio_" + token_hex(12), level=form["difficulty"], form=form["id"],
                               request_no=next(request_numbers), report_revision=rng.randrange(2, 40),
                               service_log=log, events=[dict(id="o13_" + token_hex(12), action=a) for a in actions]))
    return dict(version=VERSION, family="O13", source=SOURCE, group=GROUP, groups=groups)


def registered_assignments(store=None):
    commitment = json.loads(COMMITMENT.read_bytes())
    if (commitment["version"] != VERSION or commitment["design_sha256"] != file_hash(DESIGN)
            or commitment["forms_sha256"] != file_hash(FORMS)):
        raise ValueError("O13 source design differs from the frozen commitment")
    expected = commitment["assignments_sha256"]
    if not PRIVATE.is_file():
        archived = (store or Storage()).get_artifact(expected)
        PRIVATE.parent.mkdir(parents=True, exist_ok=True)
        install_snapshot(PRIVATE, archived.read_bytes())
    if file_hash(PRIVATE) != expected:
        raise ValueError("Diagnostic assignments differ from the frozen digest")
    return PRIVATE


def freeze():
    if COMMITMENT.is_file():
        registered_assignments()
        return
    PRIVATE.parent.mkdir(parents=True, exist_ok=True)
    if not PRIVATE.exists():
        install_snapshot(PRIVATE, json_bytes(create_assignments()))
    stored = Storage().register_artifact(PRIVATE)
    if stored != file_hash(PRIVATE):
        raise ValueError("Assignment archive digest differs")
    install_snapshot(COMMITMENT, json_bytes(dict(
        version=VERSION, role="diagnostic", group=GROUP, source=SOURCE,
        design_sha256=file_hash(DESIGN), forms_sha256=file_hash(FORMS), assignments_sha256=stored,
        trios=6, trios_per_difficulty=2, events_per_trio=3,
        design="One permitted correction, one embargoed request with a component fault, one embargoed request with a controlled discrepancy per trio.",
        coverage="One complete service log and one unavailable service log per difficulty. Availability applies to all three siblings.",
        scoring="No predictions, training or threshold selection during collection. Count one independent operation.",
        reference_source="Prospective controlled simulation. Original registers, assignment and scoped completion witnesses retained separately from model inputs."
    )))


if __name__ == "__main__":
    freeze()
    print("O13 assignment commitment verified.")
