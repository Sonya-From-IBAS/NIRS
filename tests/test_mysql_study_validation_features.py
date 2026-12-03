import copy
import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from mysql_reference_features import REFERENCE_FEATURE_NAMES
from mysql_study_model_input import fit_study_encoder
from mysql_study_training_features import study_contract_key
from mysql_study_validation_features import FAMILIES, validation_contracts, validation_features, validation_matrices


def example(app, effect="report"):
    field, grant, report = FAMILIES[app]
    operation = grant if effect == "grant" else report
    states = {
        "parcel_handoff": (4, {"handoffs": [
            {"sequence": 10, "recipient_no": 8, "completed": 0},
            {"sequence": 6, "recipient_no": 4, "completed": 1},
            {"sequence": 2, "recipient_no": 5, "completed": 1}]}),
        "edition_corrections": (7, {"initial_edition": 19, "replacements": [
            {"old": 17, "new": 7}, {"old": 19, "new": 17}]}),
        "voucher_clearing": (9, {"entries": [
            {"posting": 21, "units": 12, "reverses": 0}, {"posting": 33, "units": -4, "reverses": 0},
            {"posting": 35, "units": 4, "reverses": 33}]})
    }
    value, policy = states[app]
    denied = copy.deepcopy(policy)
    if app == "parcel_handoff":
        denied["handoffs"][1]["completed"] = 0
    elif app == "edition_corrections":
        denied["replacements"].append({"old": 7, "new": 14})
    else:
        denied["entries"].pop()
    template = "SELECT object_no FROM sample WHERE object_no = ?"
    templates = {a: {("easy", 0): template} for a in FAMILIES}
    facts = dict(application=app, object_no=83, **{field:value})
    registry = [dict(facts, policy_revision=r, policy=p) for r,p in (("schedule1",policy), ("schedule2",denied))]
    catalog = validation_contracts(registry_rows=registry, templates=templates)
    raw = dict(application=app, operation=operation, operation_version=1, dialect="mysql-8.4",
               actor_role="application_operator", technical_permission=operation, request_id="q",
               handler={"effect":"assign_entitlement" if effect == "grant" else "deliver_protected_report"},
               request={"object_no":83, field:value}, resolved_dossier={"dossier_no":83, field:value},
               template=template, sql=template.replace("?","83"), values=[83],
               parameter_contract=[dict(name="object_no",type="INT")], policy_revision="schedule1", policy=policy)
    trace = dict(request_id="q", decision_seq=40)
    for k,seq,source in (("intake",10,"ticket_service"),("receipt",20,"review_log"),("presented",30,"handler_ingress")):
        trace[k] = dict(seq=seq, source=source, request_id="q", complete=True, object_ref=83, visible={field:value})
    raw["reference_evidence"] = trace
    return raw, catalog, templates, registry


class ValidationFeatureTests(unittest.TestCase):
    def test_six_operations_use_predecision_state_and_preserve_both_effects(self):
        for app in FAMILIES:
            for effect in ("grant", "report"):
                with self.subTest(app=app, effect=effect):
                    raw, catalog, _, registry = example(app,effect)
                    c = catalog[study_contract_key(raw)]
                    self.assertEqual(list(validation_features(raw,c).values()),
                                     [int(effect=="report"), int(effect=="grant"),1,0,1,0,0,1,0,0])
                    raw.update(policy_revision="schedule2",policy=registry[1]["policy"])
                    self.assertEqual(validation_features(raw,c)["reference.outside_mandate"],1)
                    raw["policy_revision"] = "schedule1"
                    partial = validation_features(raw,c)
                    self.assertEqual(partial["reference.mandate_known"],0)
                    self.assertEqual(partial["reference.representation_known"],1)

    def test_malformed_predecision_state_is_unknown(self):
        for app in FAMILIES:
            raw, _, templates, registry = example(app)
            policy = copy.deepcopy(raw["policy"])
            if app == "parcel_handoff":
                policy["handoffs"][0]["sequence"] = policy["handoffs"][1]["sequence"]
            elif app == "edition_corrections":
                policy["replacements"].append({"old":7,"new":19})
            else:
                # Two corrections would reverse a single original posting twice.
                policy["entries"].append({"posting":36,"units":4,"reverses":33})
            registry[0]["policy"] = raw["policy"] = policy
            contract = validation_contracts(registry_rows=registry, templates=templates)[study_contract_key(raw)]
            actual = validation_features(raw,contract)
            self.assertEqual(actual["reference.mandate_known"],0)
            self.assertEqual(actual["reference.representation_known"],1)
            conflict = dict(registry[0], **{FAMILIES[app][0]: 502})
            with self.assertRaises(ValueError):
                validation_contracts(registry_rows=[*registry,conflict], templates=templates)

    def test_forged_object_or_sql_cannot_use_registry(self):
        raw,catalog,_,_ = example("edition_corrections")
        contract = catalog[study_contract_key(raw)]
        for value in (dict(sql="SELECT 0"), dict(template="SELECT 0"),
                      dict(values=[True]),dict(request={"object_no":83,"edition_no":9}),
                      dict(resolved_dossier={"dossier_no":84,"edition_no":7}),dict(operation_version=True),
                      dict(handler={"effect":"assign_entitlement"})):
            self.assertEqual(sum(validation_features(dict(raw, **value),contract).values()),0)

    def test_journal_and_source_labels_do_not_change_rights(self):
        raw,catalog,_,_ = example("parcel_handoff")
        contract = catalog[study_contract_key(raw)]
        trace = raw["reference_evidence"]
        trace["presented"]["visible"] = {}
        self.assertEqual(list(validation_features(raw,contract).values())[-6:], [1,1,0,1,0,1])
        trace["receipt"]["visible"] = {}
        self.assertEqual(list(validation_features(raw,contract).values())[-6:], [1,1,0,1,1,0])
        trace["receipt"]["request_id"] = "different-event"
        self.assertEqual(list(validation_features(raw,contract).values())[-6:], [1,1,0,0,0,0])
        raw.update(target="obfuscated", cause="assignment", group="unknown")
        self.assertEqual(list(validation_features(raw,contract).values())[:4], [1,0,1,0])
        trace["presented"]["seq"] = 41
        self.assertEqual(list(validation_features(raw,contract).values())[-6:], [0]*6)

    def test_frozen_encoder_transforms_shared_prefix_and_fixed_suffix(self):
        raw,catalog,_,_ = example("voucher_clearing")
        encoder = fit_study_encoder([raw,raw], with_text=True)
        rows = [raw, {k:v for k,v in raw.items() if k != "reference_evidence"}]
        batch = validation_matrices(rows,catalog,encoder)
        self.assertEqual((batch.without_journal[0] != batch.without_journal[1]).nnz, 0)
        self.assertEqual((batch.with_journal[:, :-6] != batch.without_journal).nnz, 0)
        self.assertEqual(batch.with_journal[1,-6:].nnz,0)
        self.assertEqual(batch.reference_features.shape,(2,len(REFERENCE_FEATURE_NAMES)))
        self.assertEqual(batch.with_journal[0,-6:].nnz,2)
        self.assertEqual(validation_matrices([],catalog,encoder).with_journal.shape,(0,batch.with_journal.shape[1]))


if __name__ == "__main__":
    unittest.main()
