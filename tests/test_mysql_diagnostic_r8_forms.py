import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from screen_mysql_diag_r8 import DESIGN, OUTPUT, PARSER, check_column_scopes, check_forms
from storage import file_hash


class DiagnosticReadFormTests(unittest.TestCase):
    def test_reserved_catalog_and_screen_cover_all_forms(self):
        design = json.loads(DESIGN.read_bytes())
        report = json.loads(OUTPUT.read_bytes())
        _, forms = check_forms(design)
        self.assertEqual(len(forms), 24)
        self.assertEqual(report["design_sha256"], file_hash(DESIGN))
        self.assertTrue(report["admissible"])

    def test_cte_cannot_expose_an_unselected_column(self):
        sql = ("WITH chosen AS (SELECT r.request_no FROM reserve_queue_requests AS r) "
               "SELECT c.revision_no FROM chosen AS c")
        with self.assertRaisesRegex(ValueError, "c.revision_no"):
            check_column_scopes(PARSER.parse(sql), "reserve_queue")

    def test_correlated_subquery_cannot_read_unknown_field(self):
        sql = ("SELECT r.revision_no FROM reserve_queue_requests AS r WHERE EXISTS "
               "(SELECT m.ordinal FROM reserve_queue_manifest AS m WHERE m.snapshot_no = r.ordinal)")
        with self.assertRaisesRegex(ValueError, "r.ordinal"):
            check_column_scopes(PARSER.parse(sql), "reserve_queue")

    def test_parameter_reordering_is_rejected(self):
        design = json.loads(DESIGN.read_bytes())
        form = design["contracts"][0]["forms"][0]
        form["sql"] = form["sql"].replace("request_no = ? AND v.revision_no", "revision_no = ? AND v.request_no")
        with self.assertRaisesRegex(ValueError, "parameter lineage"):
            check_forms(design)


if __name__ == "__main__":
    unittest.main()
