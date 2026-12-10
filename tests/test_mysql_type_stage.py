from pathlib import Path
import sys
import unittest

import numpy as np
from sklearn.naive_bayes import MultinomialNB

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mysql_type_metrics import TYPE_CLASSES, hierarchy_label, summarize_type_chain
from train_mysql_type_stage import class_ranking


class TypeStageTests(unittest.TestCase):
    def test_binary_decision_controls_final_label_and_error_attribution(self):
        examples = [
            ("legit", "legit", "sqli", "legit"),
            ("legit", "non_legit", "sqli", "legit"),
            ("sqli", "legit", "sqli", "sqli"),
            ("privilege", "non_legit", "exfiltration", "privilege"),
            ("exfiltration", "non_legit", "exfiltration", "exfiltration"),
            ("obfuscated", "non_legit", "obfuscated", "obfuscated"),
        ]
        rows = [dict(target_class=target, binary_label=binary, type_label=kind, flat_label=flat)
                for target, binary, kind, flat in examples]
        score = summarize_type_chain(rows)

        self.assertEqual(hierarchy_label("legit", "sqli"), "legit")
        self.assertEqual(hierarchy_label("non_legit", "sqli"), "sqli")
        self.assertEqual(score["flat"]["correct"], 6)
        self.assertEqual(score["hierarchy"]["correct"], 3)
        self.assertEqual(score["hierarchy"]["legit_false_positives"], 1)
        self.assertEqual(score["conditional_types"]["rows"], 4)
        self.assertEqual(score["conditional_types"]["correct"], 3)
        errors = score["errors"]
        self.assertEqual(errors["binary_false_alarm"], 1)
        self.assertEqual(errors["binary_missed_non_legit"], 1)
        self.assertEqual(errors["wrong_type_after_gate"], 1)
        self.assertEqual(errors["by_type"]["sqli"], dict(support=1, binary_miss=1, wrong_type=0, correct=0))
        self.assertEqual(errors["by_type"]["privilege"], dict(support=1, binary_miss=0, wrong_type=1, correct=0))

    def test_top_two_naive_bayes_tie_matches_native_class_order(self):
        model = MultinomialNB().fit(np.eye(len(TYPE_CLASSES)), TYPE_CLASSES)
        sample = np.zeros((1, len(TYPE_CLASSES)))
        labels, scores = class_ranking(model, sample)
        self.assertEqual(labels.tolist(), [model.classes_[:2].tolist()])
        self.assertEqual(labels[:, 0].tolist(), model.predict(sample).tolist())
        np.testing.assert_allclose(scores, [[0.25, 0.25]])


if __name__ == "__main__":
    unittest.main()
