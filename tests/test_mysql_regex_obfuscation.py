from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mysql_regex_obfuscation import REASONS, obfuscation_hits
from superviz_observed_parameters import SQL_TOKENS


def detect(sql):
    tokens = [(match.lastgroup, match.group()) for match in SQL_TOKENS.finditer(sql)
              if match.lastgroup not in {"space", "line_comment", "block_comment"}]
    return obfuscation_hits(tokens)


class ObfuscationRules(unittest.TestCase):
    def test_combinations_and_neighbours(self):
        examples = [
            ("reverse_roundtrip", "REVERSE(CONCAT(REVERSE(title),':'))",
             "CONCAT(REVERSE(title), REVERSE(subtitle))"),
            ("measured_padding", "LENGTH(LEFT('____', units)) + 2",
             "LENGTH(LEFT(title, units)) + 2"),
            ("arithmetic_cancellation", "units + 17 - 17", "units + 17 - 17 * price"),
            ("coded_choice", "ELT(4 - 2 * (a IS NULL) - (b IS NULL), 'a','b','c','d')",
             "ELT(code + 1, 'a', 'b', 'c', 'd')"),
            ("literal_fragment", "CONCAT(code, SUBSTRING('x:x', 2, 1))",
             "CONCAT(code, SUBSTRING(title, 2, 1))"),
            ("literal_length", "units DIV CHAR_LENGTH('abc')", "CHAR_LENGTH('abc')"),
            ("transformed_branch", "CASE (units+1)*(units+2) WHEN 6 THEN 'one' ELSE 'more' END",
             "CASE units WHEN 1 THEN 'one' ELSE 'more' END"),
        ]
        for rule, positive, control in examples:
            with self.subTest(rule=rule):
                self.assertIn("obfuscated." + rule, detect("SELECT " + positive))
                self.assertEqual(detect("SELECT " + control), [])

    def test_numeric_index_variants_and_ordinary_data(self):
        self.assertIn("obfuscated.coded_choice",
                      detect("SELECT SUBSTRING('XQW', MOD(part + 2,3) + 1,1)"))
        self.assertIn("obfuscated.measured_padding",
                      detect("SELECT IF(CHAR_LENGTH(CONCAT(title,'zz')) > 2,'a','b')"))
        self.assertEqual(detect("SELECT CHAR_LENGTH(CONCAT(title,subtitle)) > 2"), [])
        self.assertEqual(detect("SELECT CHAR_LENGTH(CONCAT(title,'.')) FROM catalogue"), [])

    def test_quoted_text_and_neutral_names(self):
        self.assertEqual(detect("SELECT 'REVERSE(REVERSE(title))', `REVERSE` FROM t"), [])
        self.assertEqual(detect("SELECT x /* x + 17 - 17 */ FROM t"), [])
        self.assertEqual(detect("SELECT units + 7 - 7 FROM t"),
                         detect("SELECT `other` + 7 - 7 FROM elsewhere"))

    def test_order_and_non_cancelled_arithmetic(self):
        hits = detect("SELECT n - 3 + 3, n DIV LENGTH('xx')")
        self.assertEqual(hits, [rule for rule in REASONS if rule in {
            "obfuscated.literal_length", "obfuscated.arithmetic_cancellation"}])
        for expr in ("n - 3 - 3", "n + 4 - 40", "n + 4 - 4.5"):
            self.assertEqual(detect("SELECT " + expr), [])
