import gzip
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from audit_mysql_study_cause_sources import TRAIN, verify_base, verify_journal
from mysql_study_training_features import study_contract_key, training_contracts


class CauseSourcesTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with gzip.open(TRAIN/"observations.jsonl.gz", "rt", encoding="utf-8") as events:
            row = next(r for r in map(json.loads, events)
                       if "receipt" in r["input"].get("reference_evidence", {})
                       and "presented" in r["input"]["reference_evidence"])
        cls.raw = row["input"]
        with gzip.open(TRAIN/"assignments.jsonl.gz", "rt", encoding="utf-8") as assignments:
            cls.plan = next(r for r in map(json.loads, assignments) if r["id"] == row["id"])
        cls.contract = training_contracts()[study_contract_key(cls.raw)]

    def test_journal_requires_no_cause_and_detects_extra_source(self):
        plan = dict(self.plan)
        del plan["cause"]
        self.assertEqual(verify_journal(self.raw, plan, self.contract)[0], "full")
        trace = dict(self.raw["reference_evidence"], component_diagnostics={"code": 1})
        with self.assertRaisesRegex(ValueError, "unexplained"):
            verify_journal(dict(self.raw, reference_evidence=trace), plan, self.contract)

    def test_unreviewed_base_and_request_fields_require_manual_review(self):
        base = {k:v for k,v in self.raw.items() if k not in {"request_id", "reference_evidence"}}
        verify_base(self.raw, base, self.contract)
        for modified in (dict(base, new_channel=[]), dict(base, request=dict(base["request"], new_event_id=7))):
            with self.assertRaisesRegex(ValueError, "Unreviewed"):
                verify_base(modified, modified, self.contract)


if __name__ == "__main__":
    unittest.main()
