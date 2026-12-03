import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from audit_mysql_p10_isolation import _integer_slots, _signature_hits
from prepare_mysql_joint_split import HASH_TYPES, signatures


class DiagnosticIsolationTests(unittest.TestCase):
    def test_masked_renamed_query_still_collides_across_template_and_sql(self):
        baseline = signatures("SELECT s.start_day FROM slots AS s WHERE s.pool_id = 4")
        renamed = signatures("SELECT a.end_day FROM work AS a WHERE a.team_id = 7")
        keys = {k:{v} for k,v in zip(HASH_TYPES, baseline)}
        self.assertEqual(_signature_hits(renamed, keys), {"sha":0, "lex":0, "shape":1})
        self.assertEqual(_signature_hits(baseline, keys), {"sha":1, "lex":1, "shape":1})

    def test_blind_integer_replay_requires_real_standalone_slots(self):
        self.assertTrue(_integer_slots("SELECT 1 WHERE (? + ?) > 0"))
        for value in ("SELECT col?", "SELECT 'x?'", "SELECT 0x?", "SELECT 1.?", "SELECT 1 /*?*/"):
            self.assertFalse(_integer_slots(value))
