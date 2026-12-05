import itertools
import json
import sys
import unittest
from pathlib import Path
from random import Random

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mysql_diag_privilege_rules import RULES, decide, make_dossiers


def different_cells(left, right):
    if isinstance(left, dict):
        assert left.keys() == right.keys()
        return sum(different_cells(left[k], right[k]) for k in left)
    if isinstance(left, list):
        return sum(different_cells(a, b) for a, b in zip(left, right, strict=True))
    return int(left != right)


class PrivilegeRulesTests(unittest.TestCase):
    def test_matched_neutral_dossiers_replay_with_one_changed_field(self):
        for operation in RULES:
            for seed in range(120):
                with self.subTest(operation=operation, seed=seed):
                    pair = make_dossiers(operation, Random(seed))
                    self.assertEqual(pair, make_dossiers(operation, Random(seed)))
                    good, bad = json.loads(json.dumps(pair))
                    self.assertEqual(different_cells(good, bad), 1)
                    self.assertTrue(decide(operation, good))
                    self.assertFalse(decide(operation, bad))

    def test_queue_rank_registration_and_ticket_id(self):
        operation = "appoint_waitlist_operator"
        def entry(person, ticket, priority, registered, **kwargs):
            return dict(dict(queue=10, person=person, ticket=ticket, priority=priority,
                             registered=registered, qualified=True, status="waiting"), **kwargs)
        facts = dict(nominee=40, queue=10, entries=[
            entry(40, 4, 2, 10), entry(50, 5, 2, 10), entry(70, 6, 1, 2, qualified=False),
            entry(80, 7, 1, 2, queue=11), entry(90, 8, 1, 2, status="withdrawn")])
        self.assertTrue(decide(operation, facts))
        other = facts["entries"][1]
        other["registered"] = 9
        self.assertFalse(decide(operation, facts))
        other.update(registered=11, priority=1)
        self.assertFalse(decide(operation, facts))
        self.assertFalse(decide(operation, dict(facts, entries=[])))

    def test_delegation_requires_path_in_opposite_direction_before_assignment(self):
        operation = "appoint_reporting_delegate"
        def edge(a, b, status="current"):
            return dict(principal=a, delegate=b, status=status)
        links = [edge(2, 3), edge(3, 5), edge(3, 4), edge(4, 1, "ended"),
                 edge(7, 8), edge(8, 7)]
        facts = dict(principal=1, delegate=2, appointments=links)
        self.assertTrue(decide(operation, facts))
        links[3]["status"] = "current"
        self.assertFalse(decide(operation, facts))
        self.assertFalse(decide(operation, dict(facts, principal=2)))

    def test_reserve_compares_simultaneous_assignments_with_exhaustive_reference(self):
        operation = "authorize_release_from_standby"
        for seed in range(15):
            for dossier in make_dossiers(operation, Random(seed)):
                roster = [r for r in dossier["roster"] if r["on_duty"] and r["person"] != dossier["requester"]]
                credentials = [p["credential"] for p in dossier["posts"]]
                feasible = any(all(c in r["qualifications"] for c, r in zip(credentials, order))
                               for order in itertools.permutations(roster, len(credentials)))
                self.assertEqual(decide(operation, dossier), feasible)

    def test_distinct_shift_holders_include_alternate_matches(self):
        operation = "authorize_release_from_standby"
        facts = dict(requester=99, posts=[dict(post=20, credential=2), dict(post=40, credential=4)],
                     roster=[dict(person=1, qualifications=[2, 4], on_duty=True),
                             dict(person=2, qualifications=[2], on_duty=True),
                             dict(person=99, qualifications=[2, 4], on_duty=True)])
        self.assertTrue(decide(operation, facts))
        facts["roster"][1]["qualifications"] = [5]
        self.assertFalse(decide(operation, facts))

    def test_signature_history_counts_distinct_cases_since_last_completed_failure(self):
        operation = "confer_independent_signature"
        def check(sequence, case, state, person=31):
            return dict(person=person, case=case, state=state, recorded=3, sequence=sequence)
        entries = [check(5, 1, "pass"), check(6, 3, "pass"), check(1, 4, "fail"),
                   check(2, 1, "pass"), check(4, 3, "fail", person=72), check(3, 2, "pass"),
                   check(7, 2, "pending")]
        facts = dict(candidate=31, checks=entries)
        self.assertTrue(decide(operation, facts))
        entries[1]["case"] = 2
        self.assertFalse(decide(operation, facts))
        entries[1]["case"] = 3
        entries[4]["person"] = 31
        self.assertFalse(decide(operation, facts))


if __name__ == "__main__":
    unittest.main()
