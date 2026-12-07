from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mysql_ml_data import Partition
from mysql_ml_evaluation import _matched_pairs, _neutral_rename, class_metrics


class FiveClassEvaluationTests(unittest.TestCase):
    def test_primary_metrics_are_five_class_and_false_alarms_are_class_specific(self):
        labels = ["legit", "legit", "sqli", "privilege", "exfiltration", "obfuscated"]
        pred = ["legit", "obfuscated", "legit", "privilege", "exfiltration", "obfuscated"]
        result = class_metrics(labels, pred)
        self.assertEqual(result["confusion_matrix"][0], [1, 0, 0, 0, 1])
        self.assertEqual(result["legit_false_positives"], 1)
        self.assertEqual(result["legit_fpr"], .5)
        self.assertEqual(result["accuracy"], 4/6)
        self.assertEqual(result["legit_false_positive_rates_by_decision"]["obfuscated"], .5)
        self.assertEqual(result["per_class"]["sqli"]["recall"], 0)
        self.assertIsNone(result["per_class"]["sqli"]["precision"])
        self.assertAlmostEqual(result["macro_f1"], (.5 + 0 + 1 + 1 + 2/3)/5)
        self.assertIsNone(class_metrics([], [])["macro_f1"])
        with self.assertRaises(ValueError):
            class_metrics(["sqli"], ["unknown"])

    def test_comparable_pairs_require_both_opposite_targets_and_unique_rows(self):
        held = Partition("validation", [], [{"target_class": "sqli", "sql_sha256": "a"},
                                            {"target_class": "legit", "sql_sha256": "b"}])
        result = _matched_pairs(held, ["sqli", "sqli"], [["a", "b"]])
        self.assertEqual(result["rows_correct"], 1)
        self.assertEqual(result["both_correct"], 0)
        for pairs in ([["b", "a"]], [["a", "b"], ["a", "b"]], [["a", "c"]]):
            with self.assertRaises(ValueError):
                _matched_pairs(held, ["sqli", "legit"], pairs)

    def test_renaming_preserves_spelling_outside_bound_identifiers(self):
        kind, changed = _neutral_rename("select t.id from orders AS t where t.tag = 't'")
        self.assertEqual(kind, "local_alias")
        self.assertEqual(changed, "select nirs_eval_relation.id from orders AS nirs_eval_relation "
                                  "where nirs_eval_relation.tag = 't'")
        self.assertEqual(_neutral_rename("SELECT orders.id FROM orders"),
                         ("physical_table", "SELECT nirs_eval_relation.id FROM nirs_eval_relation"))
        self.assertEqual(_neutral_rename("SELECT t.a FROM (SELECT 2 AS a) AS t")[0], "local_alias")
        for sql in ("SELECT t.id FROM items t JOIN other b ON b.a=t.id",
                    "SELECT t.t FROM items t", "SELECT catalog.id FROM app.catalog",
                    "SELECT a.id FROM b", "SELECT * FROM foo; SELECT * FROM other",
                    "SELECT /* relevant hint */ a FROM foo", "SELECT a+3 FROM t"):
            with self.subTest(sql=sql):
                self.assertIsNone(_neutral_rename(sql))
