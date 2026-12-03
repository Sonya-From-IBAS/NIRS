import sys
import unittest
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mysql_presentation_audit import EditorGrant, attribution, observe_transition


class PresentationAuditTests(unittest.TestCase):
    grant = EditorGrant("vial-7", "site", frozenset({"operator"}), 0, 40, 5)

    def observe(self, **kwargs):
        return observe_transition("sample-1", "vial-7", "site", 14, **kwargs)

    def test_edit_and_real_decoder_failure_produce_identical_snapshots(self):
        edited, edit_receipts = self.observe(edit_actor="operator")
        failed, fault_receipts = self.observe(encoded_value="invalid-lot-number")
        self.assertEqual(edited, failed)
        self.assertEqual(edit_receipts[0].keys(), fault_receipts[0].keys())
        self.assertEqual(attribution(edited, edit_receipts, self.grant), "approved_edit")
        denied = replace(self.grant, allowed_editors=frozenset({"technician"}))
        self.assertEqual(attribution(edited, edit_receipts, denied), "unapproved_edit")
        self.assertEqual(attribution(failed, fault_receipts, None), "component_fault")
        self.assertEqual(attribution(failed, [], self.grant), "unknown")
        self.assertEqual(attribution(edited, edit_receipts + fault_receipts, self.grant), "unknown")

    def test_observed_denial_requires_a_known_scoped_grant(self):
        trace, receipts = self.observe(edit_actor="assistant")
        self.assertEqual(attribution(trace, receipts, replace(self.grant, allowed_editors=frozenset())),
                         "unapproved_edit")
        for invalid in (None, frozenset({"assistant"}),
                        replace(self.grant, object_id="vial-8"), replace(self.grant, field="method"),
                        replace(self.grant, valid_until=20), replace(self.grant, valid_from=21),
                        replace(self.grant, known_at=21), replace(self.grant, complete=False),
                        replace(self.grant, valid_from=True), replace(self.grant, allowed_editors=None),
                        replace(self.grant, allowed_editors=frozenset({""}))):
            with self.subTest(grant=invalid):
                self.assertEqual(attribution(trace, receipts, invalid), "unknown")
        granted = replace(self.grant, allowed_editors=frozenset({"assistant"}), valid_from=20, known_at=20)
        self.assertEqual(attribution(trace, receipts * 2, granted), "approved_edit")

    def test_mismatched_correlation_field_state_and_time_cannot_attribute(self):
        trace, (receipt,) = self.observe(encoded_value="")
        for field, value in (("request_id", "sample-2"), ("object_id", "vial-9"),
                             ("field", "method"), ("before", 18), ("after", 15),
                             ("event_at", 9), ("event_at", 31), ("received_at", 19),
                             ("received_at", 40), ("actor", "technician"), ("outcome", "decoded")):
            with self.subTest(field=field, value=value):
                self.assertEqual(attribution(trace, [dict(receipt, **{field:value})], self.grant), "unknown")
        self.assertEqual(attribution(dict(trace, after_at=40), [receipt], self.grant), "unknown")
        self.assertEqual(attribution(trace, [receipt], self.grant, decision_at=25), "unknown")

    def test_numeric_value_and_incomplete_inputs_do_not_identify_a_fault(self):
        trace, receipts = self.observe(encoded_value="14")
        self.assertEqual(trace["before"], trace["after"])
        self.assertEqual(attribution(trace, receipts, self.grant), "unknown")
        failed, receipts = self.observe(encoded_value="invalid")
        bad_receipt = receipts[0].copy()
        del bad_receipt["object_id"]
        self.assertEqual(attribution(failed, [bad_receipt], self.grant), "unknown")
        self.assertEqual(attribution({}, receipts, self.grant), "unknown")
        with self.assertRaises(ValueError):
            self.observe(edit_actor="operator", encoded_value="14")


if __name__ == "__main__":
    unittest.main()
