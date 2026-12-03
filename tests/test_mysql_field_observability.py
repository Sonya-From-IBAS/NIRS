import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from check_mysql_field_observability import historical_check


class LaboratoryObservabilityTests(unittest.TestCase):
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
