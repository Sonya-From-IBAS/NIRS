import csv
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import mysql_ml_tuning as tuning
from mysql_ml_data import Partition
from mysql_ml_pipeline import sql_input


class GroupedTuningTests(unittest.TestCase):
    def test_extensions_require_edge_winner_and_repeated_gain(self):
        def candidate(value, scores, weight=None):
            return {"params": {"C": value, "class_weight": weight},
                    "folds": [{"macro_f1": score} for score in scores],
                    "mean_macro_f1": sum(scores) / len(scores), "worst_class_recall": 0.1}

        base = [candidate(value, [0.50, 0.50, 0.50]) for value in tuning.C_VALUES[:-1]]
        one_win = candidate(10.0, [0.90, 0.40, 0.40])
        two_wins = candidate(10.0, [0.60, 0.55, 0.49])
        self.assertEqual(list(tuning.boundary_candidates(base + [one_win])), [])
        self.assertEqual(list(tuning.boundary_candidates(base + [two_wins])),
                         [{"C": 100.0, "class_weight": None}])

    def test_fold_macro_and_pooled_recall(self):
        y = np.array(list(tuning.CLASSES) * 3)
        predictions = y.copy()
        predictions[np.arange(0, len(y), 5)] = "sqli"
        folds = [(np.array([j for j in range(len(y)) if j // 5 != i]),
                  np.arange(5 * i, 5 * i + 5)) for i in range(3)]
        result = tuning.evaluate_oof(y, predictions, folds)
        self.assertEqual(result["worst_class_recall"], 0)
        self.assertEqual(result["oof_confusion"][0][1], 3)
        self.assertAlmostEqual(result["mean_macro_f1"], (0 + 2 / 3 + 3) / 5)

    def test_training_cache_and_oof_membership(self):
        inputs, labels = [], []
        from hashlib import sha256
        for group in range(9):
            for idx, target in enumerate(tuning.CLASSES):
                sql = f"SELECT {group}, {idx}"
                inputs.append(sql_input(sql))
                labels.append({"sql_sha256": sha256(sql.encode()).hexdigest(),
                               "group_id": str(group), "target_class": target})
        train = Partition("train", inputs, labels)
        params = [{"C": 1.0, "class_weight": None}]
        with tempfile.TemporaryDirectory() as tmp, patch.object(tuning, "MODELS", ("logistic",)), \
                patch.object(tuning, "VIEWS", ("structure",)), patch.object(tuning, "parameters", return_value=params), \
                patch.object(tuning, "boundary_candidates", return_value=[]):
            first = tuning.run_tuning(train, tmp, jobs=1)
            with patch.object(tuning, "compute_trial", side_effect=AssertionError("cache was ignored")):
                cached = tuning.run_tuning(train, tmp, jobs=1)
            self.assertEqual(first, cached)
            with (Path(tmp) / "oof_predictions.csv").open(newline="", encoding="utf-8") as file:
                rows = list(csv.DictReader(file))
            self.assertEqual([r["sql_sha256"] for r in rows], [r["sql_sha256"] for r in labels])
            self.assertEqual(len({(r["fold"], r["group_id"]) for r in rows}), 9)
            self.assertTrue(all(r["logistic_structure"] in tuning.CLASSES for r in rows))
