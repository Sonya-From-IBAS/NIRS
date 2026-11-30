import csv
import json
import sys
import unittest
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import audit_mysql_external_pilot as pilot


class ExternalPilotTests(unittest.TestCase):
    def test_target_field_and_author_marker(self):
        prefix = "wget http://example.invalid/bookstore_current/Books.jsp?"
        self.assertEqual(pilot.book_value(prefix + "name=Blue+Moon", "legit"), "Blue Moon")
        self.assertEqual(pilot.book_value(prefix + "name=Blue%26Gold~~~", "sqli"), "Blue&Gold")
        self.assertIsNone(pilot.book_value(prefix + "name=title&category_id=1~~~", "sqli"))
        self.assertIsNone(pilot.book_value(prefix + "name=a&name=b~~~", "sqli"))
        self.assertIsNone(pilot.book_value(prefix + "name=~~~", "sqli"))
        self.assertIsNone(pilot.book_value(prefix + "name=word~~~", "legit"))

    def test_text_binding_and_fixed_structure(self):
        for value in ["O'Brien", "A\\B", "A\\'B", "{title}?", "~~~"]:
            sql = pilot.diagnostic_sql(value)
            literal = next(t.group() for t in pilot.TOKEN.finditer(sql) if t.lastgroup == "string")
            self.assertEqual(literal[1:-1].replace("''", "'").replace("\\\\", "\\"), value)
            self.assertEqual(sql.replace(literal, "?"), pilot.TEMPLATE)

    def test_positive_lineage_needs_position_distinct_parent_and_textual_evidence(self):
        pairs, _ = pilot.waf_pairs(["Select", "Blue", "blue", "a", "b", "same", "cc"],
                                   ["SELECT", "BLUE", "bLuE", "B", "A", "same", "%63c"])
        self.assertEqual(len(pairs), 1)
        self.assertEqual(pairs[0]["standalone_change_scope"], "recognized_keywords_only")
        self.assertEqual(pilot.change_scope("SELECT 'Day'", "SELECT 'DAY'"), "other")
        self.assertEqual(pairs[0]["mysql_event_effect"], "unknown")
        with self.assertRaises(ValueError):
            pilot.waf_pairs(["a"], [])

    def test_exported_roles_uniqueness_and_matched_controls(self):
        with (pilot.OUT / "bookstore_members.csv").open(encoding="utf-8", newline="") as f:
            events = list(csv.DictReader(f))
        summary = json.loads((pilot.OUT / "summary.json").read_bytes())
        self.assertEqual(len({r["event_id"] for r in events}), len(events))
        self.assertEqual(len({r["value_sha256"] for r in events}), len(events))
        self.assertEqual(set(r["role"] for r in events), {"open_development_pilot"})
        self.assertEqual(Counter(r["source_label"] for r in events), summary["controlled_labels"])
        matched = Counter(r["source_label"] for r in events if r["in_punctuation_matched_slice"] == "1")
        self.assertGreater(matched["legit"], 0)
        self.assertEqual(matched["legit"], matched["sqli"])
        self.assertEqual(set(summary["registered_overlap"]["matched_ledger_rows"].values()), {0})
        self.assertEqual(summary["registered_overlap"]["reserved_sqlstateguard"], {"legit": 20, "sqli": 30})
        self.assertEqual(summary["admitted_independent_diagnostic"], 0)


if __name__ == "__main__":
    unittest.main()
