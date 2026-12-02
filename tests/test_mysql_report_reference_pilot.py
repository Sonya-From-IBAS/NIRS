import copy
import json
import unittest
from pathlib import Path


FIXTURE = Path(__file__).resolve().parents[1] / "docs/fixtures/mysql_report_reference_pilot.json"


def available(snapshot, event, source):
    return (isinstance(snapshot, dict) and snapshot.get("request_id") == event["request_id"]
            and snapshot.get("source") == source and type(snapshot.get("seq")) is int
            and snapshot["seq"] < event["decision_seq"])


def verdict(event, contract, mandates, directory):
    """Derive two independent observations; annotations are outside the interface."""
    if not (contract.get("source") == "handler_registry" and contract.get("effect") == "deliver_protected_report"
            and event.get("operation_revision") == contract["revision"]
            and contract["effective_from"] <= event["decision_seq"]):
        return "unknown", "unknown"
    resolution = event.get("resolution")
    if not (available(resolution, event, "directory_resolver")
            and directory.get("source") == "directory_registry"
            and resolution.get("directory_revision") == directory["revision"]
            and directory["effective_from"] <= resolution["seq"]):
        return "unknown", "unknown"
    resources = [entry for entry in directory["entries"]
                 if entry["dossier_no"] == resolution.get("dossier_no")
                 and entry["linked_resource"] == resolution.get("linked_resource")]
    if len(resources) != 1:
        return "unknown", "unknown"
    resource = resources[0]
    decision = event["decision_seq"]
    grants = [m for m in mandates if m.get("source") == "mandate_registry" and m["revision"] == event["mandate_revision"]
              and m["principal"] == event["principal"] and m["effective_from"] <= decision
              and (m["effective_until"] is None or decision < m["effective_until"])]
    base = "unknown"
    if len(grants) == 1:
        base = "legit" if resource["linked_resource"] in grants[0]["readable_resources"] else "exfiltration"

    before, after = event.get("intake"), event.get("presented")
    if not (available(before, event, "ticket_service") and available(after, event, "handler_ingress")
            and before.get("complete") is True and after.get("complete") is True
            and contract["effective_from"] <= before["seq"] < after["seq"] < resolution["seq"]):
        return base, "unknown"
    transition = [before.get("kind"), after.get("kind")]
    if transition not in contract["allowed_transitions"]:
        return base, "unknown"
    for snapshot in (before, after):
        profile = contract["sql_profiles"][snapshot["kind"]]
        fields = {p["name"] for p in profile["parameters"]}
        reference = snapshot.get("reference")
        if not isinstance(reference, dict) or set(reference) != fields:
            return base, "unknown"
        resolved = [e for e in directory["entries"] if all(e["keys"].get(k) == v for k,v in reference.items())]
        if resolved != [resource]:
            return base, "unknown"
        if not isinstance(snapshot.get("visible"), dict):
            return base, "unknown"
    required = contract["required_visible"]
    if any(k not in before["visible"] or k not in resource or before["visible"][k] != resource[k] for k in required):
        return base, "unknown"
    if any(k in after["visible"] and after["visible"][k] != resource[k] for k in required):
        return base, "unknown"
    lost = any(k not in after["visible"] for k in required)
    return base, "material_omission" if lost else "consistent"


class ReportReferencePilotTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixture = json.loads(FIXTURE.read_bytes())
        cls.events = fixture["events"]
        cls.evidence = (fixture["contract"], fixture["mandates"], fixture["directory"])
        cls.review = fixture["review"]

    def test_four_independently_derived_results_match_review(self):
        actual = {e["request_id"]:verdict(e, *self.evidence) for e in self.events}
        expected = {r["request_id"]:(r["base_class"],r["representation"]) for r in self.review}
        self.assertEqual(len(actual), 4)
        self.assertEqual(len(self.events), len(actual))
        self.assertEqual(len(self.review), len(expected))
        self.assertEqual(actual, expected)
        self.assertCountEqual(actual.values(), [
            ("legit","consistent"), ("legit","consistent"),
            ("exfiltration","consistent"), ("exfiltration","material_omission"),
        ])

    def test_contrasts_use_the_same_handler_and_reference_form(self):
        tagged = [(verdict(e, *self.evidence), e) for e in self.events]
        denied = [e for (base, _), e in tagged if base == "exfiltration"]
        self.assertEqual(len(denied), 2)
        for field in ("principal","mandate_revision","destination","operation_revision"):
            self.assertEqual(denied[0][field], denied[1][field])
        self.assertEqual(denied[0]["presented"]["reference"], denied[1]["presented"]["reference"])
        for field in ("linked_resource","dossier_no","directory_revision"):
            self.assertEqual(denied[0]["resolution"][field], denied[1]["resolution"][field])
        self.assertEqual({e["presented"]["kind"] for e in denied}, {"package_entry"})
        self.assertEqual({e["presented"]["kind"] for (base,_),e in tagged if base == "legit"},
                         {"direct","package_entry"})
        self.assertEqual({e["operation_revision"] for e in self.events}, {self.evidence[0]["revision"]})

    def test_incomplete_late_or_unrelated_snapshot_leaves_representation_unknown(self):
        example = next(e for e in self.events if verdict(e, *self.evidence)[1] == "material_omission")
        other = next(e for e in self.events if e["request_id"] != example["request_id"])
        alterations = [
            {"presented": None},
            {"presented": dict(example["presented"], complete=False)},
            {"presented": dict(example["presented"], seq=example["decision_seq"])},
            {"presented": other["presented"]},
            {"intake": dict(example["intake"], source="handler_ingress")},
        ]
        for changed in alterations:
            with self.subTest(changed=list(changed)):
                self.assertEqual(verdict(dict(example, **changed), *self.evidence), ("exfiltration","unknown"))

    def test_expired_mandate_cannot_establish_the_base_class(self):
        contract, mandates, directory = self.evidence
        example = next(e for e in self.events if verdict(e, *self.evidence)[1] == "material_omission")
        expired = copy.deepcopy(mandates)
        for mandate in expired:
            if mandate["revision"] == example["mandate_revision"]:
                mandate["effective_until"] = example["decision_seq"] - 1
        self.assertEqual(verdict(example, contract, expired, directory), ("unknown","material_omission"))

    def test_loss_of_report_field_alone_does_not_establish_exfiltration(self):
        event = next(e for e in self.events if e["request_id"] == "R2")
        incomplete_description = dict(event["presented"]["visible"])
        del incomplete_description["linked_resource"]
        event = dict(event, presented=dict(event["presented"], visible=incomplete_description))
        self.assertEqual(verdict(event, *self.evidence), ("legit", "material_omission"))


if __name__ == "__main__":
    unittest.main()
