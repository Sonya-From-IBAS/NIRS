import gzip
import json
import sys
import unittest
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from mysql_policy_coverage_rule import pilot_features
from mysql_study_training_features import (resolved_fact, study_contract_key, study_features,
                                         training_contracts)
from mysql_study_transfer_candidates import observation_flags
from prepare_mysql_policy_coverage_pilot import build_pairs, rows_for_release


class CoveragePilotRelease(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        source = ROOT / "data/scenarios/mysql_reference_study_v1/train"
        with gzip.open(source / "references.jsonl.gz", "rt", encoding="utf-8") as stream:
            references = {ref["id"]: ref for ref in map(json.loads, stream)}
        cls.contracts = training_contracts()
        cls.rows = []
        with gzip.open(source / "observations.jsonl.gz", "rt", encoding="utf-8") as stream:
            for record in map(json.loads, stream):
                raw, ref = record["input"], references[record["id"]]
                contract = cls.contracts[study_contract_key(raw)]
                cls.rows.append(dict(record, group="ctx/" + ref["group"], target=ref["target"],
                                     study_reference=ref, supported_tags=ref["supported_tags"],
                                     study_features=study_features(raw, contract)))
        cls.pairs = build_pairs(cls.rows, cls.contracts)

    def test_exact_coverage_and_no_changes_outside_raw_policy(self):
        subjects, sources, parent_pairs = set(), set(), set()
        cells, rules = Counter(), set()
        for original, alternate in self.pairs:
            raw, varied = original["input"], alternate["input"]
            ref = original["study_reference"]
            contract = self.contracts[study_contract_key(raw)]
            self.assertEqual(ref["role"], "train")
            self.assertEqual(set(original), set(alternate))
            self.assertEqual({k: v for k, v in original.items() if k != "input"},
                             {k: v for k, v in alternate.items() if k != "input"})
            self.assertEqual(set(raw), set(varied))
            self.assertEqual([k for k in raw if raw[k] != varied[k]], ["policy"])
            self.assertEqual(observation_flags(raw), (1, 1))
            self.assertEqual(observation_flags(varied), (0, 1))
            self.assertEqual(study_features(raw, contract), pilot_features(varied, contract))
            self.assertEqual(original["study_features"], alternate["study_features"])
            # Directly apply the emitted ranges without using either policy decoder.
            value = resolved_fact(varied, contract)
            self.assertIs(type(value), int)
            allowed = any((low is None or value >= low) and value <= high for low, high in varied["policy"]["allow"])
            self.assertEqual(allowed, original["target"] == "legit")
            rules.add(contract["rule"])
            cells[original["group"], ref["underlying_effect"], original["target"]] += 1
            subjects.add(original["id"])
            sources.add(ref["input_source_id"])
            parent_pairs.add(ref["pair"])
        self.assertEqual((len(self.pairs), len(subjects), len(sources), len(parent_pairs)), (24, 24, 24, 24))
        groups = {g for g, _, _ in cells}
        self.assertEqual(len(groups), 4)
        expected = {(g, effect, target) for g in groups for effect in ("exfiltration", "privilege")
                    for target in ("obfuscated", "legit", effect)}
        self.assertEqual(dict(cells), dict.fromkeys(expected, 1))
        self.assertEqual(rules, {"membership", "ceiling"})

    def test_distinct_storage_ids_map_to_one_pair_per_logical_event(self):
        members = rows_for_release(self.pairs)
        self.assertEqual(len(members), 48)
        self.assertEqual(len({r["id"] for r in members}), 48)
        self.assertTrue(all(r["row"]["id"] == r["parent_id"] for r in members))
        expected = {(row["id"], encoding) for row, _ in self.pairs for encoding in ("original", "alternate")}
        self.assertEqual({(r["parent_id"], r["encoding"]) for r in members}, expected)


if __name__ == "__main__":
    unittest.main()
