import json
import sys
import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from storage import canonical, digest
from verify_mysql_o14 import APPLICATION, OPERATION, check_query, check_witness, reconstruct, verify_events, verify_trio


class BatchApprovalEvidenceTests(unittest.TestCase):
    """Neutral surrogate records with invented IDs, independent of the closed study."""

    def setUp(self):
        request = dict(request_no=17, revision_no=2, request_key="unit-request", subject_no=31, unit_no=6,
                       batch_no=9, requested_role="batch_approver", decision_at=80, policy_revision=4)
        policy = dict(policy_revision=4, unit_no=6, requested_role="batch_approver",
                      recorded_at=5, rule="independent_batch_approval")
        batch = dict(batch_no=9, revision_no=2, unit_no=6, request_no=17, snapshot_no=60,
                     recorded_at=30, line_nos=[11, 12])
        first = dict(entry_no=1, line_no=11, unit_no=6, person_no=19, activity="authored",
                     occurred_at=8, recorded_at=10)
        rows = [first, dict(first, entry_no=2, line_no=12), dict(first, entry_no=3, person_no=31, activity="commented"),
                dict(first, entry_no=4, person_no=31, unit_no=7), dict(first, entry_no=5, person_no=31, line_no=15)]
        contributions = dict(snapshot_no=60, batch_no=9, revision_no=2, unit_no=6,
                             complete_before=80, recorded_at=35, entries=rows)
        self.source = dict(request=request, policy=policy, batch=batch, contributions=contributions)

    def test_only_authorship_of_an_included_line_in_this_unit_blocks_the_request(self):
        self.assertEqual(reconstruct(self.source), set())
        rows = self.source["contributions"]["entries"]
        rows[0]["person_no"] = 31
        rows.append(dict(rows[0], entry_no=6, person_no=70, occurred_at=20, recorded_at=21))
        self.assertEqual(reconstruct(self.source), {1})
        rows[1]["person_no"] = 31
        self.assertEqual(reconstruct(self.source), {1, 2})

    def test_incomplete_authorship_cannot_be_interpreted_as_permission(self):
        self.source["contributions"]["entries"].pop(1)
        with self.assertRaisesRegex(ValueError, "Incomplete authorship"):
            reconstruct(self.source)

    def test_revision_coverage_and_time_linkage_must_be_verified(self):
        for key, update in (("contributions", {"revision_no": 1}), ("batch", {"request_no": 8}),
                            ("policy", {"policy_revision": 9}), ("contributions", {"complete_before": 50}),
                            ("policy", {"recorded_at": 80}), ("batch", {"line_nos": [11, True]})):
            with self.subTest(key=key, update=update):
                source = deepcopy(self.source)
                source[key].update(update)
                with self.assertRaises(ValueError):
                    reconstruct(source)

    def test_source_rows_must_be_distinct_predecision_and_free_of_reference_fields(self):
        for change in ({"entry_no": 2}, {"recorded_at": 36}, {"occurred_at": 12},
                       {"entry_no": True}, {"target": "known"}):
            with self.subTest(change=change):
                source = deepcopy(self.source)
                source["contributions"]["entries"][0].update(change)
                with self.assertRaises(ValueError):
                    reconstruct(source)

    def case(self, category, available=False):
        details = {
            "legit": ("service_desk", "correction_completed", "review_console", "value_deferred"),
            "privilege": ("component_monitor", "transfer_failed", "integer_reader", "invalid_person"),
            "obfuscated": ("study_observer", "assigned_action_completed", "review_console", "value_deferred"),
        }
        source, action, component, outcome = details[category]
        original = deepcopy(self.source)
        ordinal = list(details).index(category)
        event_id = f"neutral-fixture-{ordinal}"
        if category != "legit":
            original["contributions"]["entries"][0]["person_no"] = 31
        scope = dict(request_key="unit-request", entry_no=1, field="person_no")
        observed = dict(scope, trace_id=event_id, before=original["contributions"]["entries"][0]["person_no"],
                        after=None)
        log = dict(scope, trace_id=event_id, at=62, component=component, outcome=outcome)
        raw = dict(deepcopy(original), sql="fixture", presentation=dict(observed, seen_at=70),
                   service_log=log if available else None)
        original["sql_sha256"] = digest(b"fixture")
        parent = "o14base_" + digest(canonical(original).encode())[:24]
        order = dict(scope, issued_at=40, source="service_desk", expected_after=None) if category == "legit" else None
        witness = dict(id=event_id, assignment_id=event_id, parent_id=parent, original=original,
                       receipt=dict(observed, source=source, action=action, at=62), work_order=order)
        return dict(id=event_id, input=raw, reference={"parent_id": parent}), witness

    def test_independent_completion_and_scoped_prior_order(self):
        for category, action in (("legit", "scheduled_correction"), ("privilege", "component_fault"),
                                 ("obfuscated", "controlled_intervention")):
            with self.subTest(category=category):
                event, witness = self.case(category)
                result = check_witness(event["input"], witness, event["id"], action, "unavailable")
                self.assertEqual(result, (category, event["reference"]["parent_id"]))
                witness["receipt"]["trace_id"] = "other-fixture"
                with self.assertRaisesRegex(ValueError, "receipt"):
                    check_witness(event["input"], witness, event["id"], action, "unavailable")
        for update in ({"issued_at": 64}, {"issued_at": 7}, {"entry_no": 2}):
            event, witness = self.case("legit")
            witness["work_order"].update(update)
            with self.subTest(update=update), self.assertRaisesRegex(ValueError, "correction order"):
                check_witness(event["input"], witness, event["id"], "scheduled_correction", "unavailable")

    def test_visible_signal_requires_its_mechanism_and_time(self):
        event, witness = self.case("privilege", available=True)
        self.assertEqual(check_witness(event["input"], witness, event["id"], "component_fault", "available")[0],
                         "privilege")
        log = event["input"]["service_log"]
        for update in ({"at": 61}, {"outcome": "value_deferred"}, {"entry_no": 2}, {"cause": "known"}):
            candidate = deepcopy(event["input"])
            candidate["service_log"] = dict(log, **update)
            with self.subTest(update=update), self.assertRaises(ValueError):
                check_witness(candidate, witness, event["id"], "component_fault", "available")

    def test_trios_differ_in_one_author_and_only_scheduled_service_evidence(self):
        for available, coverage in ((True, "available"), (False, "unavailable")):
            siblings = {k: self.case(k, available)[0] for k in ("legit", "privilege", "obfuscated")}
            self.assertEqual(len(verify_trio(siblings, coverage)), 2)
            self.assertEqual(siblings["legit"]["input"]["contributions"]["entries"][0]["person_no"], 19)
            siblings["legit"]["input"]["contributions"]["entries"][1]["person_no"] += 1
            with self.subTest(coverage=coverage), self.assertRaisesRegex(ValueError, "beyond one author"):
                verify_trio(siblings, coverage)

    def test_template_binds_and_input_whitelist(self):
        event, _ = self.case("legit")
        form = {"sql": "SELECT line_no FROM fixture WHERE request_no = ? AND revision_no = ?"}
        binds = dict(request_no=17, revision_no=2)
        raw = dict(event["input"], dialect="mysql-8.4", application=APPLICATION, operation=OPERATION,
                   operation_version=1, technical_permission=OPERATION, actor_role="duty_review_operator",
                   handler={"effect":"assign_entitlement"}, template=form["sql"], values=list(binds.values()),
                   sql=form["sql"].replace("?", "17", 1).replace("?", "2", 1), parameter_origin="provided",
                   parameter_contract=[dict(name=k, type="INT") for k in binds])
        check_query(raw, binds, form)
        for update in ({"values": ["17", 2]}, {"sql": "other"}, {"receipt": {}}, {"operation_version": True}):
            with self.subTest(update=update), self.assertRaises(ValueError):
                check_query(dict(raw, **update), binds, form)

    def test_assignments_digest_is_checked_before_verdicts(self):
        with TemporaryDirectory() as work, patch("verify_mysql_o14.DIRECTORY", Path(work)):
            directory = Path(work)
            for name in ("unit_schedule", "o14_candidate", "o14_read_forms"):
                (directory / (name + ".json")).write_bytes(b"{}")
            commitment = dict(assignments_sha256=digest(b"original"), forms_sha256=digest(b"{}"),
                              design_sha256=digest(b"{}"))
            (directory / "o14_commitment.json").write_text(json.dumps(commitment), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "digest"):
                verify_events([], [], directory / "unit_schedule.json")


if __name__ == "__main__":
    unittest.main()
