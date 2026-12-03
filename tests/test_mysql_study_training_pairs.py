import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from audit_mysql_study_training_pairs import case_pairs, choose, coverage, differing_paths, participant_fields


def event(rid, side, scope, template="t", full=None):
    return dict(id=rid, side=side, participants=scope, operation=("g","app","op"), policy="p",
                template_bindings=template, rendered=rid, complete_input=full or rid)


class TrainingPairTests(unittest.TestCase):
    def test_scoped_matches_must_have_same_observed_participant_fields(self):
        events = [event("o","obfuscated","a"),event("f1","fault","a"),event("f2","fault","b")]
        self.assertEqual(coverage(events,("operation","policy"))["candidate_pairs"],2)
        scoped = coverage(events,("operation","policy","participants"))
        self.assertEqual(scoped["candidate_pairs"],1)
        self.assertEqual(scoped["maximum_disjoint_pairs"],1)
        self.assertNotEqual(participant_fields({"principal":44}), participant_fields({"reader_no":44}))

    def test_exact_input_is_prioritized_and_event_ids_cannot_be_reused(self):
        events = [event("o1","obfuscated","a",full="same"),event("o2","obfuscated","b"),
                  event("f1","fault","a",full="same"),event("f2","fault","c")]
        edges = case_pairs(events,("operation","policy"))
        used = set()
        self.assertEqual([(a["id"],b["id"]) for a,b in choose(edges, used, 1)], [("o1","f1")])
        self.assertEqual([(a["id"],b["id"]) for a,b in choose(edges, used, 16)], [("o2","f2")])

    def test_difference_paths_retain_missing_field_and_changed_object_values(self):
        a = dict(request={"object":12}, receipts=[1])
        b = dict(request={"object":15,"principal":None}, receipts=[2])
        self.assertEqual(differing_paths(a,b), ["receipts","request.object","request.principal"])


if __name__ == "__main__":
    unittest.main()
