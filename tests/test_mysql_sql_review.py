"""The SQL-only review requires source agreement and explicit candidate eligibility."""
import itertools
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from review_mysql_sql_labels import read_votes, review_outcome


class SqlTextReviewTests(unittest.TestCase):
    def test_only_agreed_candidates_are_admitted(self):
        source_labels = ("legit", "sqli")
        votes = (*source_labels, "uncertain")
        for disposition, source, a, b in itertools.product(
            ("candidate", "unresolved", "quarantine"), source_labels, votes, votes
        ):
            with self.subTest(disposition=disposition, source=source, a=a, b=b):
                admitted = review_outcome(disposition, source, a, b) == "accepted"
                self.assertEqual(admitted, disposition == "candidate" and source == a == b)

    def test_frozen_reviews_cover_every_distinct_source_sql(self):
        rows = read_votes()
        self.assertEqual(len(rows), 1700)
        for key in rows:
            self.assertRegex(key, r"^[0-9a-f]{64}$")
