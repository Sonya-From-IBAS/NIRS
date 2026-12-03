import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import register_mysql_diagnostic_p10 as registry
import register_mysql_diagnostic_e09 as consent_registry
import mysql_diagnostic_publication as publication


class DiagnosticPublicationTests(unittest.TestCase):
    def test_one_unresolved_overlap_holds_the_entire_group_out_of_the_registry(self):
        boundary = {"admissible":False, "reasons":["historical_fingerprint_or_group_overlap"]}
        store = Mock()
        with TemporaryDirectory() as tmp, patch.object(registry, "OUT", Path(tmp)), \
                patch.object(publication, "_existing_report", return_value=None), \
                patch.object(registry, "audit_isolation", return_value=boundary):
            decision = registry.publish(store)
            self.assertEqual(decision["status"], "held_for_review")
            self.assertEqual((decision["candidate_events"], decision["admitted"]), (12, 0))
            self.assertEqual(json.loads((Path(tmp) / "review.json").read_bytes()), decision)
            self.assertFalse((Path(tmp) / "admission.json").exists())
            store.write.assert_not_called()
            store.register_artifact.assert_not_called()

    def test_existing_admission_cannot_be_replaced_by_a_different_result(self):
        store = Mock()
        with TemporaryDirectory() as tmp, patch.object(consent_registry, "OUT", Path(tmp)), \
                patch.object(publication, "_existing_report", return_value=None), \
                patch.object(publication, "_archives", return_value={}), \
                patch.object(consent_registry, "audit_isolation", return_value={"admissible":True}):
            frozen = Path(tmp) / "admission.json"
            original = b'{"spec":{"release":"different"}}'
            frozen.write_bytes(original)
            with self.assertRaisesRegex(ValueError, "already frozen"):
                consent_registry.publish(store)
            self.assertEqual(frozen.read_bytes(), original)
            store.write.assert_not_called()
