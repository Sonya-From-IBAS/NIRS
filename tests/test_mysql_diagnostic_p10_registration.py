import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import register_mysql_diagnostic_p10 as registry


class DiagnosticPublicationTests(unittest.TestCase):
    def test_one_unresolved_overlap_holds_the_entire_group_out_of_the_registry(self):
        boundary = {"admissible":False, "reasons":["historical_fingerprint_or_group_overlap"]}
        store = Mock()
        with TemporaryDirectory() as tmp, patch.object(registry, "OUT", Path(tmp)), \
                patch.object(registry, "_existing_report", return_value=None), \
                patch.object(registry, "audit_isolation", return_value=boundary):
            decision = registry.publish(store)
            self.assertEqual(decision["status"], "held_for_review")
            self.assertEqual((decision["candidate_events"], decision["admitted"]), (12, 0))
            self.assertEqual(json.loads((Path(tmp) / "review.json").read_bytes()), decision)
            self.assertFalse((Path(tmp) / "admission.json").exists())
            store.write.assert_not_called()
            store.register_artifact.assert_not_called()
