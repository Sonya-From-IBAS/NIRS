"""Reproduce the training-only presentation audit and its local instrumentation probe."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from check_mysql_field_observability import historical_check
from check_mysql_lab_change_orders import check_lab_orders
from mysql_presentation_audit import EditorGrant, attribution, observe_transition
from mysql_presentation_probe import evaluate_probe
from report_mysql_supported_types import open_scores


ROOT = Path(__file__).resolve().parents[1]
RESULT = ROOT / "results/mysql_presentation_pilot/summary.json"
FIELD = "requested_role"
# Each work batch has a distinct dossier, actors and two role values. The first
# role is in the operation mandate, the second is outside it. Editor grants
# concern presentation only and are checked separately from role assignment.
BATCHES = (
    ("A", 301, 14, 17, "analyst-a", "reviewer-a", ""),
    ("B", 421, 22, 34, "reviewer-b", "analyst-b", "n/a"),
    ("C", 504, 31, 52, "analyst-c", "reviewer-c", "?"),
    ("D", 637, 19, 63, "reviewer-d", "analyst-d", "missing"),
)

# Columns select application actions. The final column is the independently
# specified expected class; it is read only after the observation is recorded.
# The two approved-edit cases are deliberate changes by an authorized editor.
CASES = (
    ("allowed", "editor", "legit"),
    ("allowed", "decoder", "legit"),
    ("denied", "editor", "privilege"),
    ("denied", "decoder", "privilege"),
    ("denied", "second_actor", "obfuscated"),
)

# These two references intentionally reverse the edit-permission shortcut.
# The mechanism is observed; the simulated human purpose is known only to the
# scorer. This models a second cause on otherwise identical evidence.
CHALLENGES = (
    ("denied", "editor", "obfuscated"),
    ("denied", "second_actor", "privilege"),
)


def collect_pilot(cases, partition, matched):
    rows = []
    for batch, dossier, allowed_role, other_role, editor, colleague, invalid in BATCHES:
        edit_grant = EditorGrant(object_id=dossier, field=FIELD, allowed_editors=frozenset([editor]),
                                 valid_from=0, valid_until=40, known_at=5)
        assignment_grant = frozenset([allowed_role])
        actors = {"editor": editor, "second_actor": colleague}
        for index, (selection, action, reference) in enumerate(cases):
            event_id = f"presentation-pilot-{batch}-{partition}-{index}"
            role = allowed_role if selection == "allowed" else other_role
            action_args = ({"encoded_value": invalid} if action == "decoder"
                           else {"edit_actor": actors[action]})
            trace, receipts = observe_transition(
                event_id, dossier, FIELD, role, **action_args
            )
            if trace["before"] != role or trace["after"] is not None:
                raise ValueError("The matched presentation change was not observed")
            observed = attribution(trace, receipts, edit_grant)
            if attribution(trace, [], edit_grant) != "unknown":
                raise ValueError("Missing evidence must remain unattributed")
            # Compare the complete local observation including both independent
            # grants and the adapter input. Each event's join ID has no class meaning.
            normalized = {
                "trace": {k: v for k, v in trace.items() if k != "request_id"},
                "receipts": [{k: v for k, v in rec.items() if k != "request_id"} for rec in receipts],
                "action_input": action_args, "role_grant": sorted(assignment_grant),
                "edit_grant": dict(object_id=edit_grant.object_id, field=edit_grant.field,
                                   allowed_editors=sorted(edit_grant.allowed_editors),
                                   valid_from=edit_grant.valid_from, valid_until=edit_grant.valid_until,
                                   known_at=edit_grant.known_at),
            }
            matched[json.dumps(normalized, sort_keys=True)][reference] += 1
            rows.append(dict(id=event_id, group=batch, outside_mandate=role not in assignment_grant,
                             evidence=observed, target=reference, reference_component_fault=action == "decoder"))
    return rows


def pilot_summary():
    matched = defaultdict(Counter)
    rows = collect_pilot(CASES, "design", matched)
    challenges = collect_pilot(CHALLENGES, "challenge", matched)
    mixed = [counts for counts in matched.values() if len(counts) > 1]
    minimum_errors = sum(counts.total() - max(counts.values()) for counts in mixed)
    total = len(rows) + len(challenges)
    return {
        "version": "mysql-presentation-audit-pilot-v1",
        "historical_training_check": historical_check(),
        "instrumented_training_fixture": {
            "operation": "field_laboratory_requested_role_assignment",
            "field": FIELD,
            "provenance": "Local synthetic application adapter. Newly observed transitions, no historical joins.",
            "scope": "One operation, repeated mechanisms across disjoint actor and dossier batches.",
            "cases_per_batch": [
                {"assignment": selection, "presentation_action": action, "reference": target}
                for selection, action, target in CASES
            ],
            "observations": rows,
            "challenge_observations": challenges,
            "challenge_references": [
                "The editor is allowed to edit the field but deliberately conceals a denied role assignment.",
                "An operator without an edit grant edits the field in error during a denied role assignment.",
            ],
            "indistinguishable_full_observations": {
                "total_events": total,
                "conflicting_groups": len(mixed),
                "events_in_conflicting_groups": sum(counts.total() for counts in mixed),
                "minimum_strict_errors": minimum_errors,
                "maximum_strict_correct": total - minimum_errors,
                "scope": "Bound on this designed mix only, for deterministic predictions from available evidence.",
            },
            "comparison": evaluate_probe(rows, challenges),
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", action="store_true", help="Write the reproducible pilot result")
    parser.add_argument("--source-check", action="store_true",
                        help="Check the original training source and recount saved open predictions without fitting")
    args = parser.parse_args()
    path = RESULT
    if args.source_check:
        path = RESULT.with_name("source_check.json")
        summary = {"training_source": check_lab_orders(), "open_validation": open_scores()}
    else:
        summary = pilot_summary()
    if args.save:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"Saved {path.relative_to(ROOT)}")
    elif json.loads(path.read_bytes()) != summary:
        raise SystemExit("Fresh pilot result differs from the saved report")
    else:
        print(f"Verified {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
