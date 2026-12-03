"""Report current independent five-class MySQL diagnostic coverage from registered releases."""
import argparse
import csv
import json
from pathlib import Path

from mysql_diagnostic_public_inventory import public_inventory
from mysql_diagnostic_reserve_inventory import reserve_inventory
from mysql_superviz_registry import install_snapshot
from storage import ROOT, Storage, file_hash
from train_mysql_grouped import as_json


OUT = ROOT / "results/mysql_diagnostic_inventory_v1"
SHORTLIST = ROOT / "results/mysql_admission/independent/candidate_ids.csv"
RESERVATION = SHORTLIST.with_name("reservation.json")
CAUSE_AUDIT = ROOT / "results/mysql_study_cause_sources/summary.json"


def historical_assignments(store):
    with SHORTLIST.open(encoding="utf-8-sig", newline="") as stream:
        ids = [r["id"] for r in csv.DictReader(stream)]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("Expected distinct listed candidates")
    with store.connect() as conn:
        conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
        versions = conn.execute("""SELECT d.name, count(DISTINCT m.observation_id) AS ids
            FROM nirs.dataset_members m JOIN nirs.dataset_versions d USING(dataset_version_id)
            WHERE m.observation_id=ANY(%s) GROUP BY d.name ORDER BY d.name""", (ids,)).fetchall()
        splits = conn.execute("""SELECT sm.split_id,d.name,sm.part, count(DISTINCT sm.observation_id) AS ids,
            count(DISTINCT sm.fold) AS folds FROM nirs.split_members sm
            JOIN nirs.dataset_versions d USING(dataset_version_id) WHERE sm.observation_id=ANY(%s)
            GROUP BY sm.split_id,d.name,sm.part ORDER BY d.name,sm.split_id,sm.part""", (ids,)).fetchall()
        scored = conn.execute("""SELECT count(DISTINCT observation_id) AS n FROM nirs.predictions
            WHERE observation_id=ANY(%s)""", (ids,)).fetchone()["n"]
        llm = conn.execute("""SELECT count(*) AS requests,
            count(*) FILTER (WHERE jsonb_typeof(specification->'ordered_observation_ids')='array'
            AND jsonb_typeof(specification->'few_shot_observation_ids')='array') AS requests_with_id_lists
            FROM nirs.llm_requests""").fetchone()
        for field in ("ordered_observation_ids", "few_shot_observation_ids"):
            llm[field + "_matched"] = conn.execute("""SELECT count(DISTINCT x.id) AS n FROM nirs.llm_requests l
                CROSS JOIN LATERAL jsonb_array_elements_text(l.specification->%s) AS x(id)
                WHERE x.id=ANY(%s)""", (field, ids)).fetchone()["n"]
    return dict(shortlist_size=len(ids), member_datasets=versions, split_assignments=splits,
                recorded_prediction_ids=scored, llm_request_id_index=llm,
                scope="Historical split membership records intended roles. It does not by itself establish an actual "
                      "model fit. Prediction and LLM indices were checked by ID only.")


def run(output=None):
    store = Storage()
    public = public_inventory()
    reserve = reserve_inventory(store)
    historic = historical_assignments(store)
    plan = json.loads(RESERVATION.read_bytes())
    target = plan["target_per_class"]
    if set(target) != set(reserve["accepted_per_class"]) or any(public["sqlstateguard"]["confirmed_by_class"].values()):
        raise ValueError("New admissions need to be reconciled with the reservation ledger")
    shortlist = public["sqlstateguard"]["shortlisted_by_class"]
    if sum(shortlist.values()) != historic["shortlist_size"]:
        raise ValueError("The published SQLStateGuard shortlist and the history check used different IDs or counts")
    cause = json.loads(CAUSE_AUDIT.read_bytes())
    if file_hash(CAUSE_AUDIT.with_name("operations.csv")) != cause["operations_sha256"]:
        raise ValueError("Operation-level cause audit differs from the summary")
    coverage = {}
    for label, goal in target.items():
        accepted = reserve["accepted_per_class"][label]
        coverage[label] = dict(target=goal, accepted=accepted, missing=goal-accepted,
            sqlstateguard_shortlisted=shortlist.get(label, 0),
            superviz26_registered_events_after_historical_group_screen=
                public["superviz26"]["remaining_after_historical_group_screen_by_class"].get(label, 0),
            observed_events_in_reserved_synthetic_groups=reserve["synthetic_candidate_events_per_class"][label])
    admitted = sum(reserve["accepted_per_class"].values())
    purpose = "Registered independent diagnostic coverage" if admitted else "Candidate inventory before diagnostic admission"
    summary = dict(purpose=purpose, target_by_difficulty_per_class=
        plan["target_per_difficulty_per_class"], coverage=coverage, public_sources=public,
        context_reservations=reserve, sqlstateguard_historical_assignments=historic,
        current_training_cause_evidence=dict(path=str(CAUSE_AUDIT.relative_to(ROOT).as_posix()),
            sha256=file_hash(CAUSE_AUDIT), train_release=cause["train_release"], operations=cause["operations"],
            evidenced_cause_records=cause["independent_cause_records"], journal=cause["totals"]))
    if output is None and not admitted:
        output = OUT
    if output is not None:
        output.mkdir(parents=True, exist_ok=True)
        install_snapshot(output / "inventory.json", as_json(summary))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        help="Directory for a new immutable inventory.json snapshot. By default, print current coverage.")
    print(as_json(run(parser.parse_args().output)["coverage"]).decode())
