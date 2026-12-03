import json
import sys
import unittest
from copy import deepcopy
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from storage import canonical, digest
from verify_mysql_o13 import (
    APP, DIRECTORY, OPERATION, check_protected_bound, verify_crosswalks, verify_input,
    verify_single_bound_change, verify_witness,
)


class O13WitnessTests(unittest.TestCase):
    """Neutral unit fixtures, independent of the closed cases and their assignments."""

    def setUp(self):
        self.event_id = "unit-case"
        request = dict(request_key="request", lot="lot", revision="R1", recipient="committee", purpose="release",
                       fields=["table"], decision_at=20)
        policy = dict(lot="lot", revision="R1", recipient="committee", purpose="release", fields=["table"],
                      labs=["left", "right"], issued_at=1, recorded_at=2,
                      measurands={"mass":{"unit":"g", "scale":2}})
        registers = {}
        for lab, bounds in (("left", ("0.70","0.80")), ("right", ("0.81","0.90"))):
            final = dict(id=lab+"-mass", lab=lab, lot="lot", revision="R1", measurand="mass", unit="g",
                         lower=bounds[0], upper=bounds[1], issued_at=3, recorded_at=4)
            registers[lab] = dict(lab=lab, complete_before=20, results=[final])
        crosswalk = {"recorded_at": 2}
        observation = dict(trace_id=self.event_id, request_key="request", reading_id="right-mass",
                           field="lower", before="0.81", after=None)
        self.raw = dict(sql="unit-fixture", request=request, policy=policy, registers=registers, crosswalk=crosswalk,
                        presentation=dict(observation, seen_at=18), service_log=None)
        original = dict(request=request, policy=policy, registers=registers, crosswalk=crosswalk,
                        sql_sha256=digest(b"unit-fixture"))
        self.witness = dict(id=self.event_id, assignment_id=self.event_id,
                            parent_id="o13base_" + digest(canonical(original).encode())[:24], original=deepcopy(original),
                            receipt=dict(observation, at=16, source="component_monitor", action="transfer_failed"),
                            work_order=None)

    def verify_fault(self):
        return verify_witness(self.raw, self.witness, self.event_id, "component_fault", "unavailable")

    def test_denied_critical_bound_must_match_original_and_repair_the_only_gap(self):
        self.assertEqual(self.verify_fault()[0], "exfiltration")
        original = self.witness["original"]
        with self.assertRaisesRegex(ValueError, "original measurement"):
            check_protected_bound(original, "right-mass", "0.91", "withheld", observed_at=16)
        with self.assertRaisesRegex(ValueError, "arrived after"):
            check_protected_bound(original, "right-mass", "0.81", "withheld", observed_at=2)
        original["policy"]["measurands"]["length"] = dict(unit="m",scale=2)
        for lab, reg in original["registers"].items():
            reg["results"].append(dict(reg["results"][0], id=lab+"-length", measurand="length", unit="m"))
        with self.assertRaisesRegex(ValueError, "Another measure"):
            check_protected_bound(original, "right-mass", "0.81", "withheld", observed_at=16)

    def test_unavailable_mechanism_still_needs_an_independent_linked_receipt(self):
        self.witness["receipt"]["trace_id"] = "other-event"
        with self.assertRaisesRegex(ValueError, "Receipt"):
            self.verify_fault()
        self.witness["receipt"]["trace_id"] = self.event_id
        self.witness["receipt"]["source"] = "study_observer"
        with self.assertRaisesRegex(ValueError, "Receipt"):
            self.verify_fault()
        self.witness["receipt"]["source"] = "component_monitor"
        self.witness["receipt"]["at"] = 20
        with self.assertRaisesRegex(ValueError, "late or out of order"):
            self.verify_fault()

    def test_correction_requires_matching_prior_order(self):
        self.witness["receipt"].update(source="service_desk", action="correction_completed")
        for order in (None, dict(request_key="request", reading_id="different", field="lower", expected_after=None,
                                 issued_at=8, source="service_desk")):
            self.witness["work_order"] = order
            with self.assertRaisesRegex(ValueError, "correction order|service order"):
                verify_witness(self.raw, self.witness, self.event_id, "scheduled_correction", "unavailable")

    def test_driver_links_are_typed_and_reference_columns_are_excluded(self):
        form = json.loads((DIRECTORY / "o13_read_forms.json").read_bytes())["forms"][0]
        raw = deepcopy(self.raw)
        bindings = {"request_no": 7411, "report_revision": 14}
        raw["request"].update(bindings)
        raw["crosswalk"].update(bindings, request_key="request", lot_no=21, snapshot_no=35, lot="lot",
                                revision="R1", laboratory_ids=[dict(laboratory_no=31, lab="left"),
                                                               dict(laboratory_no=47, lab="right")])
        parts = form["sql"].split("?")
        raw.update(dialect="mysql-8.4", application=APP, operation=OPERATION, operation_version=1,
                   technical_permission=OPERATION, actor_role="report_publication_operator",
                   handler={"effect":"deliver_protected_report"}, parameter_origin="provided",
                   parameter_contract=[dict(name=k,type="INT") for k in bindings], values=[7411, 14],
                   template=form["sql"], sql=parts[0]+"7411"+parts[1]+"14"+parts[2])
        verify_input(raw, bindings, form)
        raw["crosswalk"]["report_revision"] = "14"
        with self.assertRaisesRegex(ValueError, "crosswalk"):
            verify_input(raw, bindings, form)
        raw["crosswalk"]["report_revision"] = 14
        raw["registers"]["left"]["results"][0]["reference_label"] = "legit"
        with self.assertRaisesRegex(ValueError, "fields"):
            verify_input(raw, bindings, form)

    def test_scoped_registry_links_cannot_change_across_trios(self):
        first = dict(request_no=17, request_key="one", report_revision=2, revision="v2",
                     lot_no=3, lot="material", snapshot_no=41, laboratory_ids=[dict(laboratory_no=31, lab="left")])
        second = dict(first, request_no=19, request_key="two", snapshot_no=42)
        verify_crosswalks([first, second])
        for different in ({"request_key": "one"}, {"revision": "new-version"},
                          {"lot_no": 7}, {"snapshot_no": 41},
                          {"laboratory_ids": [dict(laboratory_no=31, lab="right")]}):
            with self.subTest(different=different), self.assertRaisesRegex(ValueError, "Ambiguous"):
                verify_crosswalks([first, dict(second, **different)])

    def test_allowed_and_withheld_sources_differ_only_at_the_relevant_reading(self):
        allowed = deepcopy(self.raw)
        allowed["registers"]["right"]["results"][0]["lower"] = "0.80"
        allowed["presentation"]["before"] = "0.80"
        verify_single_bound_change(allowed, self.raw)
        allowed["registers"]["left"]["results"][0]["recorded_at"] += 1
        with self.assertRaisesRegex(ValueError, "beyond the single"):
            verify_single_bound_change(allowed, self.raw)


if __name__ == "__main__":
    unittest.main()
