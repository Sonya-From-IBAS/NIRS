from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from evaluate_mysql_cascade_comparison import match_budget
from evaluate_mysql_routing import replay_selection


class CascadeComparisonTest(unittest.TestCase):
    def test_equal_budget_ranks_relative_to_each_cutoff_and_breaks_ties_by_row_order(self):
        policy = {"score": "top2_gap", "thresholds": {"legit": 0.25, "other": 0.75}}
        predictions = [{"predicted": "legit", "top2_gap": 0.25},
                       {"predicted": "sqli", "top2_gap": 0.5},
                       {"predicted": "exfiltration", "top2_gap": 0.75},
                       {"predicted": "obfuscated", "top2_gap": 1.0}]
        self.assertEqual(match_budget(predictions, policy, 2), [True, True, False, False])
        self.assertEqual(match_budget(predictions, policy, 1), [False, True, False, False])
        with self.assertRaises(ValueError):
            match_budget(predictions, policy, 5)

    def test_replay_preserves_the_local_label_when_kimi_has_no_usable_label(self):
        rows = [{"target_class": "sqli", "predicted": "legit"},
                {"target_class": "obfuscated", "predicted": "legit"},
                {"target_class": "legit", "predicted": "legit"}]
        archive = [{"label": "sqli", "total_tokens": 10},
                   {"label": None, "total_tokens": 20},
                   {"label": "sqli", "total_tokens": 40}]
        final, summary = replay_selection(rows, archive, [True, True, False])
        self.assertEqual(final, ["sqli", "legit", "legit"])
        self.assertEqual((summary["fixed"], summary["introduced"], summary["fallback"]), (1, 0, 1))
        self.assertEqual(summary["total_tokens"], 30)
