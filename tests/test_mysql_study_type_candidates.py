import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from run_mysql_study_type_candidates import nominate, population_metrics, protected_types


class Scores:
    classes_ = np.asarray(["exfiltration", "obfuscated", "privilege", "sqli"])

    def decision_function(self, matrix):
        return matrix


def metrics(tp, faults, total):
    return {"classes": {"obfuscated": {"correct": tp}}, "technical_faults_called_obfuscated": faults,
            "ordinary_called_obfuscated": total}


class TypeCandidateTests(unittest.TestCase):
    def test_sqli_is_protected_in_both_directions(self):
        scores = np.asarray([[5, 0, 0, -2], [4, 6, 5, 8], [0, 1, 2, 0]])
        self.assertEqual(protected_types(["sqli", "privilege", "exfiltration"], Scores(), scores),
                         ["sqli", "obfuscated", "privilege"])

    def test_eligible_selection_guards_and_order(self):
        arms = ["a", "b", "c", "d"]
        plan = {"tie_order":["b", "c", "d", "a"], "selection":{"ordinary_faults":369, "obfuscated":700}}
        data = {"legacy_full":metrics(30, 8, 14), "a":metrics(50,9,13), "b":metrics(34,8,15),
                "c":metrics(31,8,14), "d":metrics(31,8,14)}
        selected = nominate(data, arms, plan)
        self.assertEqual((selected["arm"], selected["status"]), ("c", "improves_with_guards"))
        data["d"] = metrics(31,7,14)
        self.assertEqual(nominate(data, arms, plan)["arm"], "d")

    def test_fallback_balances_both_rates_and_marks_research_only(self):
        plan = {"tie_order":["a", "b"], "selection":{"ordinary_faults":369, "obfuscated":700}}
        data = {"legacy_full":metrics(50, 8, 14), "a":metrics(70,20,30), "b":metrics(64,12,22)}
        selected = nominate(data, ["a", "b"], plan)
        self.assertEqual((selected["arm"], selected["status"]), ("b", "exploratory"))

    def test_population_distinguishes_direct_and_end_to_end_and_benign_fp(self):
        rows = [dict(target="legit", supported_tags=["legit"], study_reference={}),
                dict(target="privilege", supported_tags=["privilege"], study_reference={"cause":"technical_fault"}),
                dict(target="obfuscated", supported_tags=["privilege", "obfuscated"], study_reference={})]
        decisions = [dict(r, type_if_flagged="obfuscated", prediction=p)
                     for r, p in zip(rows, ["obfuscated", "legit", "obfuscated"])]
        result = population_metrics(rows, decisions)
        self.assertEqual(result["type_only"]["technical_faults_called_obfuscated"], 1)
        self.assertEqual(result["end_to_end"]["technical_faults_called_obfuscated"], 0)
        self.assertEqual(result["end_to_end"]["obfuscated"]["precision"], 0.5)
        self.assertEqual(result["end_to_end"]["fpr"], 1)


if __name__ == "__main__":
    unittest.main()
