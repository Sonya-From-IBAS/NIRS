import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mysql_release_features import extract_features


class ReleaseFeatures(unittest.TestCase):
    def test_returned_fields_are_distinguished_from_filter_fields(self):
        query = ("SELECT customer, COUNT(amount) FROM ledger "
                 "WHERE customer IS NOT NULL AND active = 1 GROUP BY customer")
        observed = extract_features(query)
        self.assertEqual(observed["qa_parse_status"], "mysql_ast")
        self.assertEqual(observed["projection_width"], 2)
        self.assertEqual(observed["direct_columns"], 1)
        self.assertEqual(observed["output_expressions_with_aggregate"], 1)
        self.assertEqual(observed["output_and_where_distinct_refs"], 1)
        self.assertEqual(observed["where_only_distinct_refs"], 1)

    def test_cte_and_subqueries_do_not_enlarge_outer_projection(self):
        query = ("WITH regions AS (SELECT city, district FROM offices) "
                 "SELECT (SELECT MAX(rank_num) FROM ratings) AS best, city "
                 "FROM regions WHERE city <> 'central'")
        observed = extract_features(query)
        self.assertEqual((observed["command"], observed["select_blocks"], observed["cte_blocks"]),
                         ("SELECT", 3, 1))
        self.assertEqual(observed["output_column_refs"], 1)
        self.assertEqual(observed["aggregate_calls"], 1)
        self.assertEqual(observed["output_expressions_with_aggregate"], 0)
        self.assertEqual(observed["output_and_where_distinct_refs"], 1)

    def test_condition_and_literal_contents_remain_separate(self):
        first = extract_features("SELECT 'SELECT WHERE INTO OUTFILE', `WHERE` FROM ledger # GRANT\n")
        second = extract_features("SELECT 'custom value', `new_name` FROM archive # detail\n")
        self.assertEqual(first, second)
        self.assertEqual(first["keyword_where"], 0)
        self.assertEqual(first["file_outputs"], 0)
        self.assertEqual(first["line_comments"], 1)

    def test_structural_file_projection_on_synthetic_totals(self):
        query = "SELECT COUNT(*) FROM (SELECT 2 AS n) AS source_data INTO OUTFILE '/dev/null';"
        features = extract_features(query)
        self.assertEqual(features["qa_parse_status"], "mysql_ast")
        self.assertEqual(features["file_outputs"], 1)
        self.assertEqual(features["output_expressions_with_aggregate"], 1)
        self.assertEqual(features["wildcard_outputs"], 0)
        self.assertNotIn("/dev/null", json.dumps(features))

    def test_three_legitimate_permission_scopes(self):
        column = extract_features("GRANT SELECT (city, zone) ON geography.places TO 'reader'@'localhost'")
        mixed = extract_features("REVOKE SELECT (city), INDEX ON geography.places FROM 'reader'@'localhost'")
        role = extract_features("REVOKE 'reviewer' FROM 'reader'@'localhost'")
        self.assertEqual(column["scope"], "column")
        self.assertEqual(column["right_select"], 1)
        self.assertEqual(column["projection_width"], 0)
        self.assertEqual(mixed["scope"], "table_and_column")
        self.assertEqual(mixed["right_index"], 1)
        self.assertEqual(role["scope"], "role_or_account")
        self.assertEqual(role["right_select"], 0)

    def test_unavailable_ast_does_not_remove_input_or_supply_fake_counts(self):
        features = extract_features("SELECT a FROM")
        self.assertEqual(features["qa_parse_status"], "mysql_ast_unavailable")
        self.assertIsNone(features["projection_width"])
        self.assertGreater(features["tokens"], 0)
        multiple = extract_features("SELECT 'x;y'; SELECT 2;")
        self.assertEqual(multiple["statements"], 2)
        self.assertEqual(multiple["qa_parse_status"], "multiple_statements")


if __name__ == "__main__":
    unittest.main()
