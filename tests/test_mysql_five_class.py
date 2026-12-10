from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from train_mysql_five_class import CLASSES, class_scores, score_rows


class FiveClassScoresTests(unittest.TestCase):
    def test_native_predictions_ties_and_published_column_order(self):
        examples = np.eye(len(CLASSES))
        samples = np.vstack((examples, np.zeros(len(CLASSES))))
        for model in (LinearSVC(dual=False, fit_intercept=False), MultinomialNB()):
            with self.subTest(model=type(model).__name__):
                model.fit(examples, CLASSES)
                ranked, scores = class_scores(model, samples)
                np.testing.assert_array_equal(ranked[:, 0], model.predict(samples))
                np.testing.assert_array_equal(ranked[-1], model.classes_[:2])
                if isinstance(model, MultinomialNB):
                    native = model.predict_proba(samples)
                    np.testing.assert_allclose(scores.sum(axis=1), 1.0)
                else:
                    native = model.decision_function(samples)
                for column, label in enumerate(CLASSES):
                    original = model.classes_.tolist().index(label)
                    np.testing.assert_allclose(scores[:, column], native[:, original])

    def test_exported_fields_scores_and_fold_alignment(self):
        members = [
            {"sql_sha256": "a", "group_id": "first", "target_class": "sqli", "fold": 2},
            {"sql_sha256": "b", "group_id": "second", "target_class": "legit"},
        ]
        values = {"legit": 0.125, "sqli": 0.5, "privilege": 0.0, "exfiltration": 0.25, "obfuscated": 0.125}
        ranked = [["sqli", "exfiltration"], ["sqli", "exfiltration"]]
        scores = [[values[label] for label in CLASSES]] * len(members)
        rows = list(score_rows(SimpleNamespace(labels=members), ranked, scores))
        expected_scores = {"score_" + label: value for label, value in values.items()}
        for member, row in zip(members, rows, strict=True):
            self.assertEqual(row, {
                **member, "fold": member.get("fold"), "predicted": "sqli", "second_class": "exfiltration",
                "best_score": 0.5, "second_score": 0.25, "top2_gap": 0.25, **expected_scores,
            })
