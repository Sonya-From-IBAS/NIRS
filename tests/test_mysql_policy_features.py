import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mysql_policy_features import policy_features


class PolicyFeaturesTest(unittest.TestCase):
    def test_equivalent_business_fields_have_the_same_representation(self):
        examples = [
            {"request": {"role_id": 61}, "policy": {"assignable_roles": [22, 61]}},
            {"request": {"reported_metric": 500}, "policy": {"publishable_metrics": [500, 300]}},
        ]
        self.assertEqual(policy_features(examples[0]), policy_features(examples[1]))
        changed = dict(examples[0], application="elsewhere", operation="outside", target="different",
                       reference={"supported_class": "different"}, actor_role="else")
        self.assertEqual(policy_features(examples[0]), policy_features(changed))

    def test_unknown_is_separate_from_a_comparable_empty_set(self):
        for data in ({}, {"policy": {}, "request": {"object_scope": 5}},
                     {"request": {"principal": 9}, "policy": {"eligible_beneficiaries": [9]}},
                     {"request": {"scope_in_new_format": 5}, "policy": {"permitted_scopes": [5]}},
                     {"request": {"row_scope": 4, "object_scope": 3}, "policy": {"permitted_scopes": [3]}}):
            self.assertEqual(policy_features(data), {})
        data = {"request": {"row_scope": 32}, "policy": {"permitted_scopes": []}}
        self.assertEqual(policy_features(data)["relation.membership.disagrees"], 1)

    def test_resolved_facts_are_not_backfilled_from_a_different_record(self):
        data = {"resolved_dossier": {"audience": 3}, "request": {"audience": 5, "version": 2},
                "policy": {"permitted_audiences": [3], "version": 2},
                "handler": {"effect": "deliver_protected_report"}}
        features = policy_features(data)
        self.assertEqual(features["evidence.comparisons"], 1)
        self.assertEqual(features["evidence.uncompared_clauses"], 1)
        self.assertEqual(features["reference.direct_business_field"], 0)
        self.assertEqual(features["handler.delivers_report"], 1)
        self.assertEqual(policy_features(dict(data, resolved_card={"version": 2})), {})

    def test_interval_boundaries_and_partial_signoff(self):
        row = {"request": {"as_of": 10}, "policy": {"valid_from": 10, "valid_through": 10}}
        self.assertEqual(policy_features(row)["evidence.agreements"], 2)
        row["policy"]["valid_through"] = 9
        self.assertEqual(policy_features(row)["relation.upper.disagrees"], 1)
        row["policy"].pop("valid_through")
        self.assertEqual(policy_features(row)["evidence.uncompared_clauses"], 1)
        partial = {"request": {"application_no": 2}, "policy": {"signoff": {"application_no": 2}}}
        self.assertEqual(policy_features(partial)["evidence.uncompared_clauses"], 2)

    def test_alternative_rows_do_not_pool_matches_and_order_is_invariant(self):
        records = [{"edition_no": 5, "audience": 6, "release_day": 9},
                   {"edition_no": 5, "audience": 7, "release_day": 11}]
        row = {"request": {"edition_no": 5, "audience": 7, "decision_day": 10},
               "policy": {"schedule": records}}
        scored = policy_features(row)
        self.assertEqual(scored["evidence.disagreements"], 1)
        records.reverse()
        self.assertEqual(scored, policy_features(row))

    def test_one_vote_is_not_a_quorum_and_metadata_cannot_supply_a_match(self):
        row = {"request": {"version": 2, "approval_file": 5},
               "policy": {"eligible": [31, 32], "quorum": 2,
                          "approvals": [{"signer": 31, "file": 5, "version": 2}]}}
        self.assertEqual(policy_features(row), {})
        row["policy"] = {"reference": {"version": 2}}
        self.assertEqual(policy_features(row), {})


if __name__ == "__main__":
    unittest.main()
