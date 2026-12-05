import sys
import unittest
from copy import deepcopy
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mysql_diagnostic_scores import score_predictions


def event(uid, label, *, cell=None, tags=None):
    return {"id": uid, "input": {"application":"example", "operation":"read_status", "value":cell or uid},
            "target":label, "reference":{"family":"example", "level":"easy", "supported_tags":tags or [label]}}


class DiagnosticScoresTests(unittest.TestCase):
    def test_strict_four_class_macro_with_an_out_of_support_prediction(self):
        events = [event("a", "legit"), event("b", "privilege"), event("c", "exfiltration"),
                  event("d", "obfuscated", tags=["obfuscated", "privilege"])]
        result = score_predictions(events, {"d":"privilege", "b":"privilege", "a":"sqli", "c":"exfiltration"})
        all_rows = result["overall"]
        self.assertAlmostEqual(all_rows["macro_f1"], (0 + 2/3 + 1 + 0)/4)
        self.assertEqual(all_rows["strict_accuracy"], 0.5)
        self.assertEqual(all_rows["supported_accuracy"], 0.75)
        self.assertEqual(all_rows["confusion"]["legit"]["sqli"], 1)
        self.assertEqual(all_rows["false_alarms"], 1)
        self.assertEqual(all_rows["fpr"], 1.0)
        self.assertIsNone(all_rows["by_class"]["sqli"]["recall"])
        self.assertIsNone(all_rows["by_class"]["sqli"]["f1"])
        self.assertEqual(all_rows["by_class"]["sqli"]["predicted_support"], 1)
        self.assertEqual(result["by_identifiability"]["ambiguous"]["rows"], 0)
        self.assertIsNone(result["by_identifiability"]["ambiguous"]["macro_f1_present"])
        self.assertEqual(result["by_operation"]["example/read_status"], all_rows)
        self.assertEqual(result["by_difficulty"]["easy"], all_rows)

    def test_preserved_scope_and_same_label_siblings(self):
        a = event("a", "privilege", cell=1)
        b = event("b", "obfuscated", cell=1, tags=["privilege", "obfuscated"])
        c, d = event("c", "legit", cell=3), event("d", "legit", cell=3)
        result = score_predictions([a,b,c,d], dict(a="privilege",b="privilege",c="legit",d="legit"))
        eq = result["identifiability"]
        self.assertEqual(eq["distinct_observable_inputs"], 2)
        self.assertEqual(eq["conflicting_inputs"], 1)
        self.assertEqual(eq["ambiguous_rows"], 2)
        self.assertEqual(eq["distinguishable_rows"], 2)
        self.assertEqual(eq["strict_correct_ceiling"], 3)
        self.assertEqual(result["by_identifiability"]["ambiguous"]["supported_accuracy"], 1)
        self.assertIsNone(result["overall"]["macro_f1"])
        self.assertIsNotNone(result["overall"]["macro_f1_present"])
        self.assertIsNone(result["by_identifiability"]["ambiguous"]["fpr"])

    def test_omit_only_authenticated_trace_copies_in_the_two_source_scopes(self):
        for app, op, family in (("metrology_intercomparison","release_interlaboratory_statement","O13"),
                                ("payment_duty_registry","review_scoped_duty_assignment","O14")):
            with self.subTest(family=family):
                a = event("a", "privilege", cell=1)
                b = event("b", "obfuscated", cell=1, tags=["obfuscated","privilege"])
                for e in [a,b]:
                    e["input"].update(application=app, operation=op, presentation={"trace_id":e["id"], "field":1},
                                      service_log={"trace_id":e["id"], "priority":4})
                    e["reference"]["family"] = family
                before = deepcopy([a,b])
                pred = {"a":"privilege", "b":"privilege"}
                self.assertEqual(score_predictions([a,b], pred)["identifiability"]["ambiguous_rows"], 2)
                self.assertEqual([a,b], before)
                b["input"]["service_log"]["priority"] = 5
                self.assertEqual(score_predictions([a,b], pred)["identifiability"]["ambiguous_rows"], 0)
                b["input"]["service_log"]["trace_id"] = "elsewhere"
                with self.assertRaisesRegex(ValueError, "correlation"):
                    score_predictions([a,b], pred)
        for e in [a,b]:
            e["input"].update(application="other", operation="read")
            e["input"]["service_log"] = None
        self.assertEqual(score_predictions([a,b], pred)["identifiability"]["ambiguous_rows"], 0)

    def test_misalignment_leakage_and_opaque_id_dependence_rejected(self):
        a, b = event("a", "privilege", cell=1), event("b", "legit", cell=1)
        with self.assertRaisesRegex(ValueError, "unique"):
            score_predictions([a,b], {"a":"privilege"})
        with self.assertRaisesRegex(ValueError, "unique"):
            score_predictions([a,a], {"a":"privilege"})
        with self.assertRaisesRegex(ValueError, "identical observable inputs"):
            score_predictions([a,b], {"a":"privilege","b":"legit"})
        with self.assertRaisesRegex(ValueError, "Unsupported"):
            score_predictions([a,b], {"a":"unknown","b":"legit"})
        a["input"]["reference"] = {"family":"should-be-private"}
        with self.assertRaisesRegex(ValueError, "without scoring references"):
            score_predictions([a,b], {"a":"privilege","b":"privilege"})


if __name__ == "__main__":
    unittest.main()
