import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mysql_presentation_probe import ARMS, _matrix, evaluate_probe


def observations():
    cases = [(False, "approved_edit", "legit"), (True, "approved_edit", "privilege"),
             (False, "component_fault", "legit"), (True, "component_fault", "privilege"),
             (True, "unapproved_edit", "obfuscated")]
    return [dict(id=f"event-{group}-{i}", group=f"batch-{group}", outside_mandate=outside,
                 evidence=evidence, target=target, reference_component_fault=(i in (2, 3)))
            for group in range(4) for i, (outside, evidence, target) in enumerate(cases)]


class PresentationProbeTests(unittest.TestCase):
    def test_paired_arms_and_strict_sample_counts(self):
        result = evaluate_probe(observations())
        json.dumps(result, allow_nan=False)
        self.assertEqual((result["folds"], result["rows"]), (4, 20))
        self.assertEqual(set(result["models"]), {"LogisticRegression", "LinearSVC", "RandomForest"})
        for model in result["models"].values():
            self.assertEqual(set(model), set(ARMS))
            for arm in model.values():
                self.assertEqual((arm["total"], arm["faults"], arm["denied_faults"]), (20, 8, 4))
                self.assertEqual([arm["by_class"][label]["total"] for label in
                                  ("legit", "privilege", "obfuscated")], [8, 8, 4])
            # On identical denied inputs at most two of three designed cases
            # can be classified correctly within a held-out work batch.
            self.assertLessEqual(model["baseline"]["correct"], 16)
            self.assertLessEqual(model["withheld_at_inference"]["correct"], 16)

    def test_hidden_observation_does_not_expose_the_cause_or_target(self):
        denied = [r for r in observations() if r["outside_mandate"]]
        self.assertEqual(len(set(map(tuple, _matrix(denied, False)))), 1)
        changed = [dict(r, target="unused", id="", group="") for r in denied]
        self.assertEqual(_matrix(denied, True), _matrix(changed, True))
        self.assertEqual(_matrix([dict(denied[0], evidence="unknown")], True), _matrix(denied[:1], False))

    def test_entirely_missing_sensor_is_scored_against_original_labels(self):
        unknown = [dict(r, evidence="unknown") for r in observations()]
        result = evaluate_probe(unknown)
        for arms in result["models"].values():
            self.assertEqual(arms["with_evidence"], arms["baseline"])
            self.assertEqual(arms["with_evidence"]["faults"], 8)
            self.assertLessEqual(arms["with_evidence"]["correct"], 16)

    def test_challenges_have_separate_denominators_and_unseen_targets_for_the_same_input(self):
        controls = observations()
        challenges = [dict(r, id="challenge-" + r["id"],
                           target="obfuscated" if r["target"] == "privilege" else "privilege")
                      for r in controls if r["outside_mandate"] and r["evidence"] != "component_fault"]
        result = evaluate_probe(controls, challenges)
        self.assertEqual(result["challenge_rows"], 8)
        for arms in result["models"].values():
            for record in arms.values():
                challenge = record["challenge"]
                self.assertEqual((record["total"], challenge["total"]), (20, 8))
                self.assertEqual(challenge["by_class"]["legit"]["total"], 0)
                self.assertLessEqual(record["correct"] + challenge["correct"], 20)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            evaluate_probe(controls, [controls[0]])
        with self.assertRaisesRegex(ValueError, "same held-out"):
            evaluate_probe(controls, challenges[:2])

    def test_rejects_repeated_id_missing_batch_and_incorrect_reference(self):
        rows = observations()
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            evaluate_probe(rows + rows[:1])
        with self.assertRaisesRegex(ValueError, "four"):
            evaluate_probe(rows[:-5])
        with self.assertRaisesRegex(ValueError, "reference composition"):
            evaluate_probe(rows[:-1])
        with self.assertRaisesRegex(ValueError, "reference composition"):
            evaluate_probe(rows[:-1] + [dict(rows[-1], target="privilege")])


if __name__ == "__main__":
    unittest.main()
