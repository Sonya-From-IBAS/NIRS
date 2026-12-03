import copy
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from verify_mysql_diagnostic_batch import cohort_evidence, permit_evidence, verify_events, verify_events_with_witnesses


def report(members):
    scope = dict(definition_no=24, revision_no=6, breakdown_no=11, metric_no=3)
    request = dict(scope, request_no=51, recipient_no=71, period_no=14, decision_minute=90)
    rows = [dict(definition_no=24, revision_no=6, period_no=14, membership_no=i, cell_no=cell,
                 participant_no=participant, recorded_minute=88) for i,(cell,participant) in enumerate(members,1)]
    return dict(request=request, policy=dict(scope, recipient_no=71, policy_version=1, minimum_contributors=2),
                report_definition=dict(scope, output_cells=[8,9], publication="indivisible"),
                membership_snapshot=dict(source="cohort_memberships", as_of_minute=90, complete=True, entries=rows))


def activation(serial):
    request = dict(request_no=35, entitlement_no=94, beneficiary_no=21, resource_no=55, action_no=2,
                   issuer_no=7, permit_serial=3, operator_no=81, decision_minute=100)
    permits = [dict(issuer_no=7, permit_serial=x, beneficiary_no=21, resource_no=55, action_no=2,
                    issued_minute=60, valid_until_minute=150, approved=True) for x in (3,4)]
    entries = [dict(sequence=1, recorded_minute=79, issuer_no=7, permit_serial=serial, request_no=16,
                    entitlement_no=17, outcome="created", expires_minute=93),
               dict(sequence=2, recorded_minute=100, issuer_no=7, permit_serial=3, request_no=27,
                    entitlement_no=28, outcome="failed", expires_minute=None)]
    return dict(request=request, policy=dict(policy_version=1, authority="permit_register", operator_no=81,
                allowed_action_no=2), issuance_snapshot=dict(source="permit_register", complete=True,
                as_of_minute=100, permits=permits), decision_sequence=3,
                activation_snapshot=dict(source="activation_ledger",complete=True,as_of_minute=100,
                through_sequence=2, entries=entries))


class BatchEvidenceTests(unittest.TestCase):
    def test_cells_count_distinct_contributors_even_for_empty_or_omitted_memberships(self):
        complete = report([(8,1),(8,2),(9,2),(9,1)])
        duplicate = report([(8,1),(8,2),(9,2),(9,2)])
        allowed, evidence = cohort_evidence(complete)
        denied, other = cohort_evidence(duplicate)
        self.assertTrue(allowed)
        self.assertFalse(denied)
        for field in ("cell_sizes","global_count"):
            self.assertEqual(evidence[field], other[field])
        self.assertEqual(evidence["witness"]["failing_cells"], [])
        self.assertEqual(other["witness"]["failing_cells"], [9])
        empty = report([(8,1),(8,2),(9,1),(9,2)])
        empty["membership_snapshot"]["entries"][2]["period_no"] += 1
        empty["membership_snapshot"]["entries"][3]["revision_no"] += 1
        self.assertEqual(cohort_evidence(empty)[0], False)
        self.assertTrue(cohort_evidence(empty)[1]["empty_cell"])

    def test_invalid_cohort_snapshots_are_not_scored(self):
        for path, value in ((("membership_snapshot","complete"),False), (("membership_snapshot","as_of_minute"),91),
                            (("membership_snapshot","entries",0,"recorded_minute"),91),
                            (("report_definition","output_cells"),[8,8]), (("policy","minimum_contributors"),True),
                            (("policy","recipient_no"),999)):
            raw = report([(8,1)])
            dest = raw
            for key in path[:-1]:
                dest = dest[key]
            dest[path[-1]] = value
            with self.subTest(path=path), self.assertRaises(ValueError):
                cohort_evidence(raw)

    def test_expired_right_and_later_failure_do_not_reset_the_permit(self):
        denied, prior = permit_evidence(activation(3))
        allowed, other = permit_evidence(activation(4))
        self.assertFalse(denied)
        self.assertTrue(prior["expired_prior"])
        self.assertEqual(prior["witness"]["matching_receipt_sequence"], 1)
        self.assertTrue(allowed)
        self.assertIsNone(other["witness"]["matching_receipt_sequence"])
        raw = activation(3)
        other_issuer = dict(raw["issuance_snapshot"]["permits"][0], issuer_no=8)
        raw["issuance_snapshot"]["permits"].append(other_issuer)
        raw["activation_snapshot"]["entries"][0]["issuer_no"] = 8
        self.assertTrue(permit_evidence(raw)[0])

    def test_unknown_receipts_retries_and_future_information_are_rejected(self):
        cases = [(("activation_snapshot","entries",0,"permit_serial"),19),
                 (("activation_snapshot","entries",0,"request_no"),35),
                 (("activation_snapshot","entries",0,"entitlement_no"),94),
                 (("activation_snapshot","entries",0,"expires_minute"),71),
                 (("activation_snapshot","entries",0,"recorded_minute"),150),
                 (("activation_snapshot","entries",0,"recorded_minute"),55),
                 (("activation_snapshot","entries",0,"outcome"),"unknown"),
                 (("activation_snapshot","through_sequence"),3),
                 (("issuance_snapshot","permits",0,"approved"),False),
                 (("decision_sequence",),2)]
        for path, value in cases:
            raw = activation(3)
            dest = raw
            for k in path[:-1]:
                dest = dest[k]
            dest[path[-1]] = value
            with self.subTest(path=path), self.assertRaises(ValueError):
                permit_evidence(raw)

    def test_two_generators_independently_reconciled_and_tamper_detected(self):
        from prepare_mysql_batch_e08 import build_events as cohort_events
        from prepare_mysql_batch_p12 import build_events as permit_events
        events = cohort_events() + permit_events()
        report, witnesses = verify_events_with_witnesses(reversed(events))
        self.assertEqual([r["id"] for r in witnesses], sorted(r["id"] for r in events))
        self.assertEqual(report, verify_events(events))
        self.assertEqual(report["pairs"], 60)
        self.assertEqual(report["by_class"], {"legit":60, "exfiltration":30, "privilege":30})
        self.assertEqual(report["by_difficulty"], {"easy":40, "medium":40, "hard":40})
        for path,value in ((("input","request","class"), "legit"), (("input","sql"),"altered"),
                           (("reference","pair"),"different"), (("reference","supported_tags"),[])):
            modified = copy.deepcopy(events)
            dest = modified[0]
            for key in path[:-1]:
                dest = dest[key]
            dest[path[-1]] = value
            with self.subTest(path=path), self.assertRaises(ValueError):
                verify_events(modified)
        with self.assertRaises(ValueError):
            verify_events(events[1:])
        with self.assertRaises(ValueError):
            verify_events([*events,events[0]])

    def test_a_second_changed_fact_in_a_pair_is_detected(self):
        from prepare_mysql_batch_e08 import build_events as cohort_events
        from prepare_mysql_batch_p12 import build_events as permit_events
        from mysql_corpus_design import token
        from storage import canonical
        events = cohort_events() + permit_events()
        changed = events[0]
        snapshot = changed["input"]["membership_snapshot"]
        row = snapshot["entries"][0]
        row["membership_no"] = max(e["membership_no"] for e in snapshot["entries"]) + 1
        ref = changed["reference"]
        changed["id"] = "e08_" + token(ref["source"], ref["pair"], canonical(snapshot))
        with self.assertRaisesRegex(ValueError, "one recorded fact"):
            verify_events(events)


if __name__ == "__main__":
    unittest.main()
