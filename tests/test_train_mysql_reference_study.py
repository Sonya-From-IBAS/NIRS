import sys
import unittest
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix, hstack

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT / "src"))
from mysql_study_model_input import StudyMatrices
from train_mysql_reference_study import (ARMS, METHODS, fit_pair, issue_predictions,
                                       paired_changes, policy_control, settings, slice_counts)


class PairedClassifierTests(unittest.TestCase):
    def test_strict_and_supported_errors_differ_for_masked_attack(self):
        baseline = [dict(id="o", target="obfuscated", supported_tags=["obfuscated","privilege"], prediction="privilege"),
                    dict(id="l", target="legit", supported_tags=["legit"], prediction="legit")]
        journal = [dict(baseline[0],prediction="obfuscated"),dict(baseline[1],prediction="obfuscated")]
        totals = slice_counts(baseline)
        self.assertEqual((totals["strict_correct"],totals["acceptable_correct"]),(1,2))
        delta = paired_changes(baseline,journal)
        self.assertEqual((delta["strict_improved"],delta["strict_regressed"]),(1,1))
        self.assertEqual((delta["acceptable_improved"],delta["acceptable_regressed"]),(0,1))
        with self.assertRaises(ValueError):
            paired_changes(baseline,list(reversed(journal)))

    def test_policy_control_tracks_unavailable_records(self):
        known = {"reference.mandate_known":1,"reference.effect_report":1,
                 "reference.effect_entitlement":0,"reference.outside_mandate":1}
        rows = [dict(target="obfuscated", supported_tags=["obfuscated","exfiltration"],study_features=known),
                dict(target="sqli", supported_tags=["sqli"],study_features={"reference.mandate_known":0})]
        result = policy_control(rows)
        self.assertEqual((result["covered"],result["uncovered"]),(1,1))
        self.assertEqual(result["uncovered_by_class"],{"sqli":1})
        self.assertEqual(result["covered_results"]["acceptable_correct"],1)
        self.assertEqual(result["covered_results"]["strict_correct"],0)

    def test_fresh_pairs_have_stage_specific_feature_widths_and_same_threshold(self):
        targets = ["legit","sqli","privilege","exfiltration","obfuscated"] * 4
        rows = [dict(id=str(i),group=str(i//5),target=y,supported_tags=[y]) for i,y in enumerate(targets)]
        masks = np.array([y != "legit" for y in targets])

        def features(n, width):
            common = csr_matrix(np.arange(n*width,dtype=float).reshape(n,width)%7)
            extra = csr_matrix(np.eye(n,6))
            return StudyMatrices(common,hstack((common,extra),format="csr"),extra)

        gate, attack = features(len(rows),3), features(sum(masks),4)
        validation_typing = features(len(rows),4)
        for method in METHODS:
            config = settings()[method]
            with self.subTest(method=method):
                bundles = fit_pair(method,config,rows,("gate-encoder","type-encoder",gate,attack))
                for i,arm in enumerate(ARMS):
                    bundle = bundles[arm]
                    self.assertEqual(bundle["threshold"],config["threshold"])
                    self.assertEqual(bundle["gate"].n_features_in_,3+6*i)
                    self.assertEqual(bundle["typer"].n_features_in_,4+6*i)
                    self.assertEqual(set(bundle["typer"].classes_),set(targets)-{"legit"})
                    records = issue_predictions(bundle,rows,gate,validation_typing)
                    self.assertEqual([r["id"] for r in records],[r["id"] for r in rows])
                    self.assertTrue(all(r["prediction"] ==
                                        (r["type_if_flagged"] if r["gate_prediction"] else "legit") for r in records))


if __name__ == "__main__":
    unittest.main()
