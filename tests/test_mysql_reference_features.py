import copy
import json
import sys
import unittest
if __package__:
    from .archived_release import historical_snapshot
else:
    from archived_release import historical_snapshot
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from mysql_reference_features import REFERENCE_FEATURE_NAMES, reference_features


@historical_snapshot("obfuscation")
class ReferenceFeatureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        pilot = ROOT / "data/pilots/mysql_obfuscation_v2"
        contracts = json.loads((pilot / "contracts.json").read_bytes())["contracts"]
        cls.contracts = {contract["id"]: contract for contract in contracts}
        cls.registries = json.loads((pilot / "registries.json").read_bytes())
        cls.groups = json.loads((pilot / "assignments.json").read_bytes())["groups"]
        events = (json.loads(row) for row in (pilot / "observations.jsonl").read_bytes().splitlines())
        cls.inputs = {event["id"]: event["input"] for event in events}

    def features(self, cid, raw):
        return reference_features(raw, self.contracts[cid], self.registries[cid])

    def test_all_contracts_encode_policy_and_recorded_snapshots_independently(self):
        for cid, group in self.groups.items():
            with self.subTest(operation=cid):
                direct, conversion, ordinary, controlled = (
                    self.features(cid, self.inputs[group[case]]) for case in
                    ("routine_direct", "routine_conversion", "out_of_scope", "controlled_concealment"))
                self.assertEqual(tuple(controlled), REFERENCE_FEATURE_NAMES)
                self.assertEqual(direct, conversion)
                self.assertEqual(direct["reference.mandate_known"], 1)
                self.assertEqual(direct["reference.stage_known"], 1)
                self.assertEqual(direct["reference.representation_known"], 1)
                self.assertEqual(direct["reference.outside_mandate"], 0)
                self.assertEqual(ordinary, {**conversion, "reference.outside_mandate": 1})
                self.assertEqual(controlled["reference.outside_mandate"], 1)
                self.assertEqual(controlled["reference.by_review"], 1)
                self.assertEqual(controlled["reference.field_omitted"] + controlled["reference.field_changed"], 1)
                effect = self.contracts[cid]["effect"]
                self.assertEqual(direct["reference.effect_report"], int(effect == "deliver_protected_report"))
                self.assertEqual(direct["reference.effect_entitlement"], int(effect == "assign_entitlement"))

    def test_unrelated_or_incomplete_snapshots_only_invalidate_dependent_facts(self):
        cid = "report_department"
        original = self.inputs[self.groups[cid]["controlled_concealment"]]
        complete = self.features(cid, original)
        for phase in ("intake", "receipt", "presented", "resolution"):
            for flaw in ("missing", "foreign", "too_late"):
                with self.subTest(phase=phase, flaw=flaw):
                    raw = copy.deepcopy(original)
                    trace = raw["reference_evidence"]
                    if flaw == "missing":
                        del trace[phase]
                    elif flaw == "foreign":
                        trace[phase]["request_id"] += "-another-request"
                    else:
                        trace[phase]["seq"] = trace["decision_seq"]
                    result = self.features(cid, raw)
                    self.assertEqual(result["reference.stage_known"], 0)
                    self.assertEqual(result["reference.mandate_known"], int(phase != "resolution"))
                    self.assertEqual(result["reference.representation_known"], int(phase == "receipt"))
                    if phase == "receipt":
                        self.assertEqual(result["reference.field_omitted"], complete["reference.field_omitted"])

    def test_unverified_policy_and_late_representation_remain_separate(self):
        cid = "report_department"
        raw = copy.deepcopy(self.inputs[self.groups[cid]["controlled_concealment"]])
        trace = raw["reference_evidence"]
        trace["mandate_revision"] = "unverified"
        trace["receipt"]["visible"] = dict(trace["intake"]["visible"])
        features = self.features(cid, raw)
        self.assertEqual(features["reference.mandate_known"], 0)
        self.assertEqual(features["reference.outside_mandate"], 0)
        self.assertEqual(features["reference.field_omitted"], 1)
        self.assertEqual(features["reference.after_review"], 1)
        self.assertEqual(features["reference.by_review"], 0)

    def test_partial_registry_preserves_only_independently_verifiable_facts(self):
        cid = "report_department"
        event = self.inputs[self.groups[cid]["controlled_concealment"]]
        contract, registry = self.contracts[cid], self.registries[cid]
        complete = self.features(cid, event)
        zero = dict.fromkeys(REFERENCE_FEATURE_NAMES, 0)
        no_mandate = {**complete, "reference.mandate_known": 0, "reference.outside_mandate": 0}
        for section in ("directory", "mandate"):
            for missing in (None, *registry[section]):
                with self.subTest(section=section, missing=missing):
                    partial = copy.deepcopy(registry)
                    if missing is None:
                        del partial[section]
                    else:
                        del partial[section][missing]
                    self.assertEqual(reference_features(event, contract, partial),
                                     zero if section == "directory" else no_mandate)
        partial = copy.deepcopy(registry)
        del partial["principal"]
        self.assertEqual(reference_features(event, contract, partial), no_mandate)
        del partial["directory"]["rows"][0][contract["fact_field"]]
        self.assertEqual(reference_features(event, contract, partial), zero)

    def test_zero_block_for_legacy_unknown_operation_and_invalid_envelopes(self):
        cid = "report_department"
        raw = self.inputs[self.groups[cid]["out_of_scope"]]
        zero = dict.fromkeys(REFERENCE_FEATURE_NAMES, 0)
        self.assertEqual(reference_features(raw), zero)
        self.assertEqual(self.features("entitlement_role", raw), zero)
        for change in ({"reference_evidence": None}, {"reference_evidence": ["invalid"]},
                       {"handler": None}, {"application": "foreign-service"},
                       {"operation_version": True}, {"values": [True]}):
            with self.subTest(change=change):
                self.assertEqual(self.features(cid, {**raw, **change}), zero)

    def test_identifier_renaming_and_untrusted_labels_do_not_enter_vector(self):
        cid = "entitlement_role"
        original = self.inputs[self.groups[cid]["out_of_scope"]]
        raw = copy.deepcopy(original)
        trace = raw["reference_evidence"]
        for snap in (trace, *(trace[k] for k in ("intake", "receipt", "presented", "resolution"))):
            snap["request_id"] = "renamed-request"
        raw.update(primary_class="arbitrary", intent="arbitrary", target=True)
        self.assertEqual(self.features(cid, raw), self.features(cid, original))
