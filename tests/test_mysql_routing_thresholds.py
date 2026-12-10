from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mysql_routing_thresholds import route, select_policy


def observation(predicted, target, score):
    return {"predicted": predicted, "target_class": target, "top2_gap": score}


class RoutingThresholdTests(unittest.TestCase):
    def test_global_threshold_preserves_ties_and_budget(self):
        rows = [
            observation("legit", "sqli", 0.1),
            observation("legit", "obfuscated", 0.2),
            observation("sqli", "sqli", 0.2),
            observation("sqli", "exfiltration", 0.2),
            observation("legit", "legit", 0.9),
        ]
        small = select_policy(rows, "top2_gap", "global", 40)
        larger = select_policy(rows, "top2_gap", "global", 80)

        self.assertEqual((small["budget_rows"], small["routed_rows"]), (2, 1))
        self.assertEqual((larger["budget_rows"], larger["routed_rows"]), (4, 4))
        self.assertEqual([route(small, row) for row in rows], [True, False, False, False, False])
        self.assertEqual([route(larger, row) for row in rows], [True, True, True, True, False])

    def test_class_thresholds_prefer_false_legit_then_fewer_calls(self):
        rows = [
            observation("legit", "exfiltration", 0.03),
            observation("legit", "legit", 0.09),
            observation("sqli", "legit", 0.10),
            observation("obfuscated", "sqli", 0.11),
            *[observation("legit", "legit", 0.20)] * 6,
        ]
        constrained = select_policy(rows, "top2_gap", "by_predicted", 20)
        relaxed = select_policy(rows, "top2_gap", "by_predicted", 50)

        self.assertEqual(constrained["thresholds"], {"legit": 0.03, "other": 0.10})
        self.assertEqual(constrained["routed_errors"], 2)
        self.assertEqual(constrained["routed_false_legit"], 1)
        self.assertEqual(relaxed["routed_errors"], 3)
        self.assertEqual(relaxed["routed_rows"], 3)
        self.assertEqual(
            [route(constrained, {k: v for k, v in row.items() if k != "target_class"}) for row in rows],
            [True, False, True, False, False, False, False, False, False, False],
        )
