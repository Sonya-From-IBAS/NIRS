"""Contract and benign counterexamples for the five-class SQL-only Regex."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import rule_detectors as rules


class RuleDetectorTests(unittest.TestCase):
    def test_text_inside_data_comment_identifier_and_hint(self):
        examples = ["SELECT 1 /* comment */", "SELECT 'DROP TABLE'",
                    "SELECT CONCAT(first_name,last_name) FROM people",
                    "SELECT 'OR 1=1', \"GRANT ALL\" FROM calendar",
                    "SELECT /*+ MAX_EXECUTION_TIME(50) */ 1",
                    "SELECT `SLEEP` FROM calendar", "SELECT 'a;b'"]
        for sql in examples:
            with self.subTest(sql=sql):
                result = rules.classify(sql)
                self.assertEqual((result.label, result.rule_id, result.matched, result.all_hits),
                                 ("legit", None, False, ()))

    def test_ordinary_filters_and_previous_disjunction_regression(self):
        for sql in ["SELECT id FROM users WHERE 1=1", "SELECT id FROM users WHERE 1=2",
                    "SELECT id FROM users WHERE id=3 OR 1=2",
                    "SELECT id FROM users WHERE id=3 AND 1=0",
                    "SELECT id FROM users WHERE id=3 OR 1=1+1",
                    "SELECT id FROM a UNION SELECT id FROM b"]:
            self.assertEqual(rules.classify(sql).label, "legit")
        # Reuse the repository's original constant-disjunction regression.
        original = "SELECT id FROM users WHERE id=3 OR 1=1"
        renamed = original.replace("users", "inventory").replace("id", "item_key")
        result = rules.classify(original)
        self.assertEqual(result.rule_id, "sqli.constant_predicate")
        self.assertEqual(rules.classify(renamed), result)
        self.assertEqual(rules.predict([original, renamed]), [result.label] * 2)

    def test_mysql_comments_are_distinct_from_data(self):
        tokens = list(rules._tokens("SELECT 1 /*!80000 + 2 */ /* + 3 */"))
        self.assertEqual([text for _, text in tokens], ["SELECT", "1", "+", "2"])
        self.assertEqual(rules.classify("SELECT 'UNION SELECT' ; SELECT VERSION()").label, "legit")

    def test_multiple_matches_one_winner_and_all_evidence_in_precedence_order(self):
        obf = next(iter(rules.OBFUSCATION_REASONS))
        priv = next(r for r in rules.ACCESS_REASONS if r.startswith("privilege."))
        sqli = next(iter(rules.SQLI_REASONS))
        with patch.object(rules, "obfuscation_hits", return_value=[obf]), \
                patch.object(rules, "_sqli_hits", return_value=[sqli]), \
                patch.object(rules, "access_hits", return_value=[priv]):
            result = rules.classify("SELECT 1; SELECT 2")
        self.assertEqual(result.all_hits, (obf, sqli, priv))
        self.assertEqual((result.label, result.rule_id, result.reason),
                         ("obfuscated", obf, rules.RULE_REASONS[obf]))

    def test_raw_text_contract(self):
        for wrong in ("", " ", None, {"sql": "SELECT 1", "target_class": "sqli"}):
            with self.assertRaises(ValueError):
                rules.classify(wrong)
