import sys
import unittest
if __package__:
    from .archived_release import historical_snapshot
else:
    from archived_release import historical_snapshot
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from report_mysql_supported_types import open_scores


class SupportedTypeTests(unittest.TestCase):
    @historical_snapshot("study")
    def test_strict_supported_base_other_type_and_missed_are_distinct(self):
        models = open_scores()["models"]
        counts = models["RandomForest"]["obfuscated"]
        self.assertEqual(counts, {"total": 150, "exact_type": 70, "supported_base_instead": 68,
                                  "other_attack_type": 10, "missed_attack": 2})
        for model in models.values():
            additional = model["obfuscated"]["supported_base_instead"]
            for scope in ("all", "attacks"):
                self.assertEqual(model[scope]["supported_correct"] - model[scope]["strict_correct"], additional)


if __name__ == "__main__":
    unittest.main()
