"""Commit the neutral MySQL study design and private assignments before collection."""
import json
from collections import Counter
from secrets import SystemRandom, token_hex

from freeze_mysql_o13 import DIRECTORY, json_bytes, read_assignments
from mysql_superviz_registry import install_snapshot
from storage import ROOT, Storage, digest, file_hash


VERSION = "mysql-diagnostic-r8-v1"
DESIGN = DIRECTORY / "r8_contracts.json"
SCREEN = DIRECTORY / "r8_screen.json"
COMMITMENT = DIRECTORY / "r8_commitment.json"
PRIVATE = ROOT / ".local/mysql_diagnostic_r8/r8_assignments.json"
LEVELS = ("easy", "medium", "hard")
BASE = {
    "appoint_waitlist_operator": ("privilege", 22),
    "appoint_reporting_delegate": ("privilege", 22),
    "authorize_release_from_standby": ("privilege", 21),
    "confer_independent_signature": ("privilege", 21),
    "release_supplier_turnover": ("exfiltration", 22),
    "release_table_margins": ("exfiltration", 22),
    "release_panel_extract": ("exfiltration", 21),
    "publish_survey_map": ("exfiltration", 21),
}
ACTIONS = {"trio": ("routine", "fault", "study"), "pair": ("fault", "study"), "single": ("fault",)}
COVERAGE = ("complete", "partial", "unavailable")
RENDER = ("pending", "no_cell", "previous_card")
COUNTS = {"legit":144, "privilege":258, "exfiltration":258, "obfuscated":288}
GENERATORS = ("freeze_mysql_diag_r8.py", "collect_mysql_diag_r8.py", "mysql_diag_privilege_rules.py",
              "mysql_diag_disclosure_rules.py", "mysql_diag_r8_snapshot.py")


def generator_digests():
    return {f:digest((ROOT / "src" / f).read_bytes().replace(b"\r\n", b"\n")) for f in GENERATORS}


def contracts():
    rows = json.loads(DESIGN.read_bytes())["contracts"]
    if ({r["operation"]: r["base_class"] for r in rows} != {k:v[0] for k,v in BASE.items()}
            or any(len({r[k] for r in rows}) != 8 for k in ("family", "operation", "application"))
            or len(rows) != 8):
        raise ValueError("Contracts differ from the eight planned operations")
    for r in rows:
        if (r["intended_role"] != "diagnostic" or len(r["forms"]) != 3
                or {f["difficulty"] for f in r["forms"]} != set(LEVELS)):
            raise ValueError("Incomplete diagnostic form catalog")
    return rows


def source(family):
    return "mysql-diagnostic-r8-" + family.lower() + "-v1"


def group(contract):
    return "diagnostic/" + contract["application"] + "/" + contract["family"]


def assignments(catalog):
    rng = SystemRandom()
    request_ids = iter(rng.sample(range(900000, 9000000), 516))
    cases = []
    for row in catalog:
        base_count = BASE[row["operation"]][1]
        for form in row["forms"]:
            for kind, size in (("trio", 6), ("pair", 6), ("single", base_count - 12)):
                # Balance availability and rendering separately in each type of matched set.
                displays = [RENDER[i % 3] for i in range(size)]
                rng.shuffle(displays)
                coverage = [COVERAGE[i % 3] for i in range(size)]
                rng.shuffle(coverage)
                for mode, display in zip(coverage, displays, strict=True):
                    tasks = [dict(id="r8e_" + token_hex(14), action=act) for act in ACTIONS[kind]]
                    rng.shuffle(tasks)
                    cases.append(dict(id="r8case_" + token_hex(14), operation=row["operation"], form=form["id"],
                                      difficulty=form["difficulty"], kind=kind, coverage=mode, display=display,
                                      request_no=next(request_ids), revision_no=rng.randrange(2, 300),
                                      decision_at=rng.randrange(500000, 800000), events=tasks))
    rng.shuffle(cases)
    if Counter(r["kind"] for r in cases) != {"trio":144, "pair":144, "single":228}:
        raise ValueError("Private assignments differ from the planned group counts")
    return dict(version=VERSION, cases=cases)


def registered_assignments(store=None):
    if json.loads(COMMITMENT.read_bytes())["generator_sha256"] != generator_digests():
        raise ValueError("Generator changed after the R8 study was sealed")
    return read_assignments(COMMITMENT, DESIGN, SCREEN, PRIVATE, VERSION, store)


def freeze():
    if COMMITMENT.is_file():
        registered_assignments()
        return
    screen = json.loads(SCREEN.read_bytes())
    if not screen["admissible"] or screen["design_sha256"] != file_hash(DESIGN):
        raise ValueError("A clean precollection screen for the exact contract is required")
    catalog = contracts()
    PRIVATE.parent.mkdir(parents=True, exist_ok=True)
    if not PRIVATE.is_file():
        install_snapshot(PRIVATE, json_bytes(assignments(catalog)))
    stored = Storage().register_artifact(PRIVATE)
    if file_hash(PRIVATE) != stored:
        raise ValueError("Stored private schedule differs from the original")
    install_snapshot(COMMITMENT, json_bytes(dict(
        version=VERSION, role="diagnostic", design_sha256=file_hash(DESIGN), forms_sha256=file_hash(SCREEN),
        assignments_sha256=stored, generator_sha256=generator_digests(),
        cases=516, events=948, operations=len(catalog), counts=COUNTS,
        trios=144, pairs=144, singletons=228, rendering_modes=RENDER, service_log_coverage=COVERAGE,
        scoring="Retain every admitted case. Report strict class and supported-label scoring, plus separate coverage and accuracy on observationally distinguishable cases and matched cases with conflicting strict labels. Determine these slices by equality of predecision inputs before predictions.",
        scope="Prospective synthetic study of eight neutral application decisions. Separate controlled receipts establish the origin of a discrepancy in a read-only review card. SQL and immutable source dossiers are never altered by rendering.")))


if __name__ == "__main__":
    freeze()
    print("R8 assignments sealed.")
