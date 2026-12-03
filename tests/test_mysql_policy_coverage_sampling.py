import sys
import unittest
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mysql_corpus_design import read_gz
from mysql_policy_coverage_sampling import CATEGORIES, seed_category, select_training_seeds
from mysql_study_training_features import study_contract_key, study_features, training_contracts
from prepare_mysql_study_training import OUT


class CoverageSamplingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        refs = {ref["id"]: ref for ref in read_gz(OUT / "references.jsonl.gz")}
        cls.contracts = training_contracts()
        cls.rows = []
        for observation in read_gz(OUT / "observations.jsonl.gz"):
            ref, raw = refs[observation["id"]], observation["input"]
            facts = study_features(raw, cls.contracts[study_contract_key(raw)])
            cls.rows.append(dict(observation, group="ctx/" + ref["group"], target=ref["target"],
                                 study_reference=ref, study_features=facts))
        cls.selected = select_training_seeds(cls.rows, cls.contracts)

    def test_matched_strata_with_independent_sources_and_known_controls(self):
        rows = self.selected
        self.assertEqual(len(rows), 24)
        used, pairs, strata = set(), set(), set()
        rules, benign = Counter(), Counter()
        for start in range(0, len(rows), 3):
            triple = rows[start:start + 3]
            strata.add((triple[0]["group"], triple[0]["study_reference"]["underlying_effect"]))
            self.assertEqual(tuple(map(seed_category, triple)), CATEGORIES)
            self.assertEqual(len({study_contract_key(r["input"]) for r in triple}), 1)
            contract = self.contracts[study_contract_key(triple[0]["input"])]
            rules[contract["rule"]] += 1
            benign[triple[2]["study_reference"]["cause"]] += 1
            for key in ("stage", "change"):
                self.assertEqual(triple[0]["study_reference"][key], triple[1]["study_reference"][key])
            for row in triple:
                ref = row["study_reference"]
                self.assertFalse(ref["witness_group"])
                self.assertNotIn(ref["pair"], pairs)
                pairs.add(ref["pair"])
                lineage = {ref[k] for k in ("source_id", "input_source_id", "source_parent_id")} - {None}
                self.assertTrue(lineage.isdisjoint(used))
                used.update(lineage)
        self.assertEqual(len(strata), 8)
        self.assertEqual(rules, {"membership": 6, "ceiling": 2})
        self.assertEqual(benign, {"unchanged": 4, "technical_fault": 4})

    def test_order_does_not_affect_membership_or_rewrite_original_rows(self):
        reordered = select_training_seeds(reversed(self.rows), self.contracts)
        self.assertTrue(all(a is b for a, b in zip(self.selected, reordered, strict=True)))

    def test_wrong_role_and_incomplete_strata_raise(self):
        with self.assertRaisesRegex(ValueError, "training events"):
            select_training_seeds([dict(self.selected[0], study_reference={"role": "validation"})], self.contracts)
        with self.assertRaisesRegex(ValueError, "No complete eligible operation"):
            select_training_seeds(self.selected[1:], self.contracts)


if __name__ == "__main__":
    unittest.main()
