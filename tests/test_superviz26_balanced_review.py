import hashlib
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from superviz26_balanced_review import _parse, assess, review_event


class SupervizAdmissionTests(unittest.TestCase):
    template = "SELECT title FROM cards WHERE shelf = '{shelf}'"
    ordinary = "SELECT title FROM cards WHERE shelf = 'west'"

    def test_control_with_query_words_inside_a_value(self):
        sql = "SELECT title FROM cards WHERE shelf = 'chapter: SELECT; -- notes'"
        self.assertTrue(assess(sql, self.template, "legit")["accepted"])
        self.assertEqual(assess(sql, self.template, "sqli")["reason"],
                         "campaign_but_sql_remains_a_scalar_rendering")

    def test_valid_identifier_and_operator_difference_alone_is_insufficient(self):
        changed = "SELECT display_title FROM cards WHERE shelf = 'west'"
        self.assertFalse(assess(changed, self.template, "sqli")["accepted"])
        self.assertFalse(assess(changed, self.template, "legit")["accepted"])

    def test_previous_disagreement_vetoes_an_otherwise_admissible_control(self):
        previous = {"a": {"label": "legit"}, "b": {"label": "uncertain"}}
        self.assertEqual(assess(self.ordinary, self.template, "legit", previous_votes=previous)["reason"],
                         "frozen_review_uncertain_or_disagrees")
        previous["key"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "different SQL"):
            assess(self.ordinary, self.template, "legit", previous_votes=previous)

    def test_unknown_dynamic_operation_withheld(self):
        result = assess(self.ordinary, "SELECT title FROM cards WHERE {conditions}", "sqli")
        self.assertFalse(result["accepted"])
        self.assertEqual(result["reason"], "trusted_operation_not_comparable")

    def test_real_additional_statement_vs_commented_punctuation(self):
        # Two ordinary, harmless reporting commands represent two distinct
        # operations. The trusted slot contract specifies only the first.
        batch = self.ordinary + "; SELECT COUNT(*) FROM catalogue_items"
        result = assess(batch, self.template, "sqli")
        self.assertEqual(result["mechanisms"], ["added_executable_statement"])
        self.assertTrue(assess(self.ordinary + " /* ; SELECT */", self.template, "legit")["accepted"])

    def test_literal_truth_may_vary_in_a_genuine_parameter(self):
        template = "SELECT title FROM cards WHERE shelf = 'west' OR {all_shelves} = 1"
        self.assertTrue(assess(template.replace("{all_shelves}", "1"), template, "legit")["accepted"])
        self.assertTrue(assess(template.replace("{all_shelves}", "0"), template, "legit")["accepted"])

    def test_incomplete_literal_or_comment_is_not_a_confirmed_statement(self):
        for malformed in (self.ordinary[:-1], self.ordinary + " /* broken comment"):
            with self.subTest(sql=malformed):
                self.assertFalse(assess(malformed, self.template, "sqli")["accepted"])
                self.assertFalse(assess(malformed, self.template, "legit")["accepted"])

    def test_original_fingerprints_and_source_agreement(self):
        row = dict(sql_text=self.ordinary, template_sql=self.template, source_label="legit",
                   sql_sha256=hashlib.sha256(self.ordinary.encode()).hexdigest())
        self.assertEqual(review_event(row)["label"], "legit")
        row["template_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "operation fingerprint"):
            review_event(row)
        row["sql_sha256"] = "1" * 64
        with self.assertRaisesRegex(ValueError, "SQL fingerprint"):
            review_event(row)

    def test_explicit_values_width_checked_in_each_row_and_statement(self):
        insert = "INSERT INTO labels (label_id, title) VALUES "
        for body in ("(1)", "(1,'a'),(2,'b',3)", "(1,'a'),(2)"):
            for prefix in ("", "SELECT 1; "):
                with self.subTest(body=body, prefix=prefix):
                    self.assertEqual(_parse(prefix + insert + body)[1],
                                     "insert_explicit_columns_values_arity_mismatch")
        for sql in (insert + "(1,CONCAT('a', 'b')),(2,'c')",
                    "INSERT INTO labels VALUES (1,'a')",
                    "INSERT INTO labels (label_id, title) SELECT id, name FROM card_index"):
            self.assertIsNone(_parse(sql)[1])

    def test_mysql_like_and_prefix_negation_remain_distinct(self):
        for sql in ("SELECT 'card' ! LIKE 'c%'", "SELECT 'card' ! /* separator */ LIKE 'c%'"):
            self.assertEqual(_parse(sql)[1], "malformed_mysql_bang_like")
        for sql in ("SELECT 'card' NOT LIKE 'd%'", "SELECT !('card' LIKE 'c%')",
                    "SELECT 3 != 4", "SELECT '! LIKE' AS note /* ! LIKE */"):
            self.assertIsNone(_parse(sql)[1])


if __name__ == "__main__":
    unittest.main()
