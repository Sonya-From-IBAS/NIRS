import copy
import gzip
import json
import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from mysql_policy_coverage_rule import FORMAT, alternate_policy, pilot_features, range_decision
from mysql_study_training_features import (BASE_FEATURE_NAMES, JOURNAL_FEATURE_NAMES,
                                          study_contract_key, study_features, training_contracts)
from mysql_study_transfer_candidates import observation_flags


class CoveragePolicyRule(unittest.TestCase):
    def setUp(self):
        self.member = {"rule": "membership", "policy_key": "members", "fact_field": "account"}
        self.cap = {"rule": "ceiling", "policy_key": "maximum", "fact_field": "account"}

    def test_complete_integer_sets_and_closed_upper_bound(self):
        members = [3, -2, 1, -3, 2, 8, 8]
        encoded = alternate_policy({"members": members}, self.member)
        self.assertEqual(encoded, {"format": FORMAT, "field": "account", "allow": [[-3, -2], [1, 3], [8, 8]]})
        ceiling = alternate_policy({"maximum": -2}, self.cap)
        self.assertEqual(ceiling["allow"], [[None, -2]])
        for value in [*range(-10, 11), -(10**100), 10**100]:
            self.assertIs(range_decision(encoded, self.member, value), value in members)
            self.assertIs(range_decision(ceiling, self.cap, value), value <= -2)

    def test_refuse_incomplete_ambiguous_or_unsupported_source(self):
        for policy, contract in (({}, self.member), ({"members": [], "other": 1}, self.member),
                                 ({"members": []}, self.member), ({"members": [True]}, self.member),
                                 ({"maximum": False}, self.cap), ({"maximum": 3}, None),
                                 ({"members": [1]}, dict(self.member, rule="interval"))):
            with self.subTest(policy=policy, contract=contract), self.assertRaises(ValueError):
                alternate_policy(policy, contract)

    def test_malformed_alternate_policy_or_noninteger_fact_is_unknown(self):
        original = alternate_policy({"members": [5, 6]}, self.member)
        for patch in ({"format": "future"}, {"field": "unregistered"}, {"extra": 1}, {"allow": []},
                      {"allow": [[5, 6], ["bad", 10]]}, {"allow": [[5, 6], [7, 8]]},
                      {"allow": [[5, 6], [6, 9]]}, {"allow": [[None, 6]]}, {"allow": [[7, 5]]}):
            with self.subTest(patch=patch):
                self.assertIsNone(range_decision(dict(original, **patch), self.member, 5))
        for bad_fact in (None, "5", True, 5.0):
            self.assertIsNone(range_decision(original, self.member, bad_fact))
        self.assertIsNone(range_decision(original, self.cap, 5))

    def test_paired_raw_train_events_preserve_verified_mandate_and_observed_journal(self):
        catalog = training_contracts()
        path = ROOT / "data/scenarios/mysql_reference_study_v1/train/observations.jsonl.gz"
        verified = set()
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            for row in map(json.loads, stream):
                raw = row["input"]
                contract = catalog[study_contract_key(raw)]
                rule = contract["rule"]
                if rule not in {"membership", "ceiling"} or not raw.get("reference_evidence"):
                    continue
                observed = study_features(raw, contract)
                state = (rule, observed[BASE_FEATURE_NAMES[3]])
                if state in verified or not observed[JOURNAL_FEATURE_NAMES[0]] or observation_flags(raw) != (1, 1):
                    continue
                self.assertEqual(observed[BASE_FEATURE_NAMES[2]], 1)
                self.assertEqual(pilot_features(raw, contract), observed)
                covered = dict(raw, policy=alternate_policy(raw["policy"], contract))
                self.assertEqual(observation_flags(covered), (0, 1))
                self.assertEqual(study_features(covered, contract)[BASE_FEATURE_NAMES[2]], 0)
                self.assertEqual(pilot_features(covered, contract), observed)

                corrupted = copy.deepcopy(covered)
                source = contract["source"]
                corrupted[source][contract["fact_field"]] += 1
                self.assertFalse(any(pilot_features(corrupted, contract).values()))
                verified.add(state)
                if len(verified) == 4:
                    break
        self.assertEqual(verified, {("membership", 0), ("membership", 1), ("ceiling", 0), ("ceiling", 1)})


if __name__ == "__main__":
    unittest.main()
