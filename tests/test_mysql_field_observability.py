import sys
import unittest
if __package__:
    from .archived_release import historical_snapshot
else:
    from archived_release import historical_snapshot
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from check_mysql_field_observability import historical_check
from check_mysql_lab_change_orders import inspect_snapshot


class LaboratoryObservabilityTests(unittest.TestCase):
    def test_new_lab_source_channel_reopens_order_review(self):
        snapshot = dict(case="one", principal=1, destination=2, selected=1,
                        directory=[dict(facts={"requested_role": 4}, keys={"dossier_no": 1}, lines=[])],
                        mandates=[{"assignable_roles": [4]}])
        inspect_snapshot(snapshot)
        snapshot["directory"][0]["change_order"] = {"id": 3}
        with self.assertRaisesRegex(ValueError, "Review the new schema"):
            inspect_snapshot(snapshot)

    @historical_snapshot("coverage")
    def test_feature_collision_and_heldout_type_predictions(self):
        audit = historical_check()
        self.assertEqual(audit["attack_feature_differences"], [])
        self.assertEqual(audit["legit_feature_differences"], ["reference.outside_mandate"])
        self.assertFalse(audit["attack_raw_inputs_equal_without_event_id"])
        rows = {r["target"]: r for r in audit["rows"]}
        for label in ("privilege", "obfuscated"):
            self.assertEqual(rows[label]["oof_type_prediction"],
                             dict(LogisticRegression="obfuscated", LinearSVC="obfuscated", RandomForest="obfuscated"))
        self.assertEqual(rows["legit"]["reference_cause"], "technical_fault")
        self.assertIsNone(rows["legit"]["oof_type_prediction"])
