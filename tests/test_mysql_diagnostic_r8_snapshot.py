import json
import sys
import unittest
from copy import deepcopy
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mysql_diag_r8_snapshot import materialize, verify_snapshot
from screen_mysql_diag_r8 import DESIGN


class SourceSnapshotTests(unittest.TestCase):
    def setUp(self):
        self.request = dict(request_no=47, revision_no=6, decision_at=110)
        self.context = dict(first=[{"origin": 4, "amount": 20}], second={"flags": [True, None]}, third="alpha")
        self.snapshot = materialize(self.request, 100, self.context)
        self.contracts = json.loads(DESIGN.read_bytes())["contracts"]

    def verify(self, source, contract=None):
        return verify_snapshot(source, self.request, 100, self.context, contract or self.contracts[0])

    def test_all_contracts_return_an_order_independent_of_physical_storage(self):
        shuffled = deepcopy(self.snapshot)
        shuffled["manifest"].reverse()
        shuffled["documents"].reverse()
        for contract in self.contracts:
            with self.subTest(operation=contract["operation"]):
                result = self.verify(shuffled, contract)
                self.assertEqual(result["sections"], 3)
                self.assertEqual(self.verify(self.snapshot, contract), result)

    def test_request_or_revision_mismatch_rejected(self):
        for key in ("request_no", "revision_no"):
            altered = deepcopy(self.snapshot)
            altered["requests"][0][key] += 1
            with self.assertRaises(ValueError):
                self.verify(altered)

    def test_duplicate_dangling_reordered_or_missing_membership_rejected(self):
        mutations = [
            lambda m: m.pop(),
            lambda m: m.__setitem__(1, m[0]),
            lambda m: m[0].update(document_no=0),
            lambda m: m[0].update(ordinal=2),
        ]
        for mutation in mutations:
            altered = deepcopy(self.snapshot)
            mutation(altered["manifest"])
            with self.assertRaises(ValueError):
                self.verify(altered)

    def test_numeric_boolean_change_and_late_record_rejected(self):
        for field in ("section_payload", "captured_tick", "source_epoch"):
            altered = deepcopy(self.snapshot)
            doc = next(d for d in altered["documents"] if d["section_key"] == "second")
            if field == "section_payload":
                doc[field]["flags"][0] = 1
            else:
                doc[field] += 20
            with self.assertRaises(ValueError):
                self.verify(altered)

    def test_counterfactual_content_has_distinct_snapshot_and_preserves_unchanged_documents(self):
        changed = deepcopy(self.context)
        changed["first"][0]["amount"] += 1
        other = materialize(self.request, 100, changed)
        self.assertNotEqual(other["requests"], self.snapshot["requests"])
        self.assertNotEqual(other["documents"][0]["document_no"], self.snapshot["documents"][0]["document_no"])
        self.assertEqual(other["documents"][1:], self.snapshot["documents"][1:])
        with self.assertRaises(ValueError):
            self.verify(other)


if __name__ == "__main__":
    unittest.main()
