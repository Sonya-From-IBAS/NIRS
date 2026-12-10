from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from report_mysql_binary import summarize_binary
from train_mysql_binary import binary_predictions, make_candidate_classifier


class BinaryCascadeTests(unittest.TestCase):
    def test_confidence_scores_increase_towards_legit(self):
        counts = np.asarray([[6, 0], [4, 0], [0, 6], [0, 4]])
        truth = ["legit", "legit", "non_legit", "non_legit"]
        for model in ("linear_svc", "multinomial_nb"):
            with self.subTest(model=model):
                classifier = make_candidate_classifier(model, 1.0).fit(counts, truth)
                labels, scores = binary_predictions(classifier, counts)
                self.assertEqual(labels.tolist(), truth)
                self.assertGreater(min(scores[:2]), max(scores[2:]))

    def test_early_legit_cap_preserves_exact_score_ties(self):
        samples = [("legit", .99), ("sqli", .9), ("legit", .9), ("exfiltration", .9),
                   ("privilege", .5), ("obfuscated", .4), ("legit", .2), ("legit", .1)]
        rows = [{"target_class": target, "legit_score": score,
                 "model_label": "legit" if score >= .5 else "non_legit"}
                for target, score in samples]

        early = summarize_binary(rows)["early_legit"]
        points = early["operating_points"]
        self.assertEqual(early["curve"]["accepted"][:3], [0, 1, 4])
        self.assertEqual(points["25"]["accepted"], 1)
        self.assertEqual(points["25"]["accepted_fraction"], .125)
        self.assertEqual(points["50"]["threshold"], .9)
        self.assertEqual(points["50"]["accepted"], 4)
        self.assertEqual(points["50"]["missed_non_legit"], 2)
        self.assertEqual(points["50"]["missed_by_class"]["sqli"]["missed"], 1)
