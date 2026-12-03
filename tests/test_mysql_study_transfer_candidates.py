import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.sparse import csr_matrix

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mysql_study_transfer_candidates import build_views, observation_flags, summarize_coverage


class TransferCandidatesTests(unittest.TestCase):
    def test_object_presence_and_policy_coverage_are_independent(self):
        unknown = {"resolved_dossier": {"object_scope": 5}, "policy": {"other_rule": [4]}}
        recognized = {"request": {"object_scope": 5}, "policy": {"permitted_scopes": [6]}}
        self.assertEqual(observation_flags({}), (0, 0))
        self.assertEqual(observation_flags(unknown), (0, 1))
        self.assertEqual(observation_flags(recognized), (1, 0))
        self.assertEqual(observation_flags(dict(recognized, resolved_card={"object_scope": 5})), (1, 1))
        self.assertEqual(observation_flags(dict(unknown, resolved_card={"number": 2})), (0, 0))
        partial = dict(recognized, policy={"permitted_scopes": [5], "other_rule": [1]})
        self.assertEqual(observation_flags(partial), (0, 0))

    def test_paired_corrections_and_single_source_ablation(self):
        names = ["context.evidence.comparisons", "context.reference.direct_business_field",
                 "context.reference.resolved_record", "parameters.slots", "sql_structure.depth",
                 "structure_delta.depth", "template_structure.depth"]
        enc = SimpleNamespace(fitted={"vector": SimpleNamespace(get_feature_names_out=lambda: names),
                                      "tfidf": SimpleNamespace(vocabulary_={"a": 0, "b": 1})})
        # Distinguishable column values make ordering and accidental reuse visible.
        full = csr_matrix(np.arange(19, dtype=np.float64).reshape(1, -1))
        ref = full[:, 9:]
        raw = [{"resolved_dossier": {"key": 9}, "policy": {"unsupported_rule": 12}}]
        result = build_views(raw, enc, ref, full)
        self.assertIs(result["legacy_full"], full)
        self.assertIs(result["facts"], ref)
        self.assertEqual((result["corrected"][:, :-1] != result["corrected_without_object"]).nnz, 0)
        self.assertEqual(result["corrected"].toarray().ravel().tolist(), [0, *range(3, 19), 0, 1])
        for arm, prefix in (("facts_parameters", [3]), ("facts_structure", [4, 5, 6]), ("facts_tfidf", [7, 8])):
            with self.subTest(arm=arm):
                self.assertEqual(result[arm].toarray().ravel().tolist(), prefix + list(range(9, 19)))
        with self.assertRaisesRegex(ValueError, "Reference facts differ"):
            build_views(raw, enc, ref * 0, full)

    def test_coverage_counts_each_event_once_and_keeps_absent_states_visible(self):
        unknown = {"resolved_dossier": {"scope": 5}, "policy": {"other_rule": [4]}}
        rows = [dict(target="privilege", input={}), dict(target="obfuscated", input=unknown),
                dict(target="obfuscated", input=unknown)]
        counts = summarize_coverage(rows)
        self.assertEqual(counts["obfuscated"], {"rule_0_object_0": 0, "rule_0_object_1": 2,
                                                "rule_1_object_0": 0, "rule_1_object_1": 0})
        self.assertEqual(counts["privilege"]["rule_0_object_0"], 1)
        self.assertEqual(sum(sum(states.values()) for states in counts.values()), len(rows))


if __name__ == "__main__":
    unittest.main()
