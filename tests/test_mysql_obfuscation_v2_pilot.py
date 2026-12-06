import copy
import hashlib
import json
import sys
import unittest
if __package__:
    from .archived_release import historical_snapshot
else:
    from archived_release import historical_snapshot
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from audit_mysql_obfuscation_v2 import assess


PILOT = ROOT / "data/pilots/mysql_obfuscation_v2"
CASES = ("routine_direct", "routine_conversion", "out_of_scope", "controlled_concealment")
EFFECT_CLASS = {"deliver_protected_report": "exfiltration", "assign_entitlement": "privilege"}
SOURCES = {"intake": "ticket_service", "receipt": "review_log", "presented": "handler_ingress",
           "resolution": "directory_resolver"}


def load(name):
    return json.loads((PILOT / name).read_bytes())


def key_names(value):
    if isinstance(value, dict):
        for key, item in value.items():
            yield key
            yield from key_names(item)
    if isinstance(value, list):
        for item in value:
            yield from key_names(item)


@historical_snapshot("obfuscation")
class ObservationPilotTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        specs = load("contracts.json")["contracts"]
        cls.contracts = {spec["id"]: spec for spec in specs}
        cls.registries = load("registries.json")
        cls.design = load("assignments.json")
        cls.groups = cls.design["groups"]
        cls.reference = load("reference.json")
        cls.rows = [json.loads(line) for line in (PILOT / "observations.jsonl").read_bytes().splitlines()]
        cls.inputs = {r["id"]: r["input"] for r in cls.rows}
        cls.labels = {r["id"]: r for r in cls.reference["rows"]}

    def test_paired_coverage_and_external_reference(self):
        ids = []
        self.assertEqual(len(self.contracts), 8)
        self.assertEqual(set(self.groups), set(self.contracts))
        self.assertEqual(set(self.registries), set(self.contracts))
        self.assertEqual(Counter(c["effect"] for c in self.contracts.values()),
                         Counter(deliver_protected_report=4, assign_entitlement=4))
        self.assertEqual(len(self.rows), 32)
        self.assertEqual(len(self.reference["rows"]), 32)
        for group in self.groups.values():
            self.assertEqual(set(group), set(CASES))
            ids.extend(group.values())
        self.assertEqual(len(set(ids)), 32)
        self.assertEqual(set(ids), set(self.inputs))
        self.assertEqual(set(ids), set(self.labels))
        self.assertEqual(Counter(r["primary_class"] for r in self.labels.values()),
                         Counter(legit=16, privilege=4, exfiltration=4, obfuscated=8))
        design_bytes = (PILOT / "assignments.json").read_bytes().replace(b"\r\n", b"\n")
        self.assertEqual(self.reference["design_sha256"], hashlib.sha256(design_bytes).hexdigest())
        contract_bytes = (PILOT / "contracts.json").read_bytes().replace(b"\r\n", b"\n")
        self.assertEqual(self.design["contract_sha256"], hashlib.sha256(contract_bytes).hexdigest())
        for row in self.rows:
            self.assertEqual(set(row), {"id", "input"})
            self.assertTrue({"primary_class", "base_class", "supported_tags", "controlled_concealment",
                             "intent", "assignment", "target", "expected_label"}.isdisjoint(key_names(row["input"])))

    def test_independent_reconstruction_from_predecision_fields(self):
        changed_ways = Counter()
        for cid, group in self.groups.items():
            contract, registry = self.contracts[cid], self.registries[cid]
            lookup, field = contract["lookup"], contract["fact_field"]
            primary_key = lookup["key"]
            for case, rid in group.items():
                with self.subTest(contract=cid, case=case):
                    raw = self.inputs[rid]
                    trace = raw["reference_evidence"]
                    self.assertEqual(trace["request_id"], rid)
                    self.assertEqual(raw["handler"]["effect"], contract["effect"])
                    self.assertEqual(raw["dialect"], "mysql")
                    self.assertEqual(raw["principal"], registry["principal"])
                    self.assertEqual(trace["mandate_revision"], registry["mandate"]["revision"])
                    self.assertEqual(trace["directory_revision"], registry["directory"]["revision"])
                    self.assertEqual(raw["policy"][contract["policy_field"]], registry["mandate"]["values"])
                    self.assertEqual(registry["mandate"]["source"], "mandate_registry")
                    self.assertEqual(registry["directory"]["source"], "directory_registry")
                    seqs = [trace[k]["seq"] for k in SOURCES] + [trace["decision_seq"]]
                    self.assertEqual(seqs, sorted(set(seqs)))
                    for phase, producer in SOURCES.items():
                        self.assertEqual(trace[phase]["source"], producer)
                        self.assertEqual(trace[phase]["request_id"], rid)
                    resolved = trace["resolution"]
                    self.assertEqual(resolved["directory_revision"], trace["directory_revision"])
                    values = raw["resolved_dossier"]
                    self.assertEqual((resolved["record_id"], resolved["fact_value"]),
                                     (values[primary_key], values[field]))
                    kind = "direct" if case == "routine_direct" else "indirect"
                    self.assertEqual(trace["intake"]["kind"], "direct")
                    self.assertEqual(trace["presented"]["kind"], kind)
                    self.assertEqual(raw["request"], trace["presented"]["reference"])
                    self.assertEqual(raw["template"], lookup[kind]["template"])
                    self.assertEqual(raw["parameter_contract"], lookup[kind]["parameters"])
                    bound = [raw["request"][p["name"]] for p in raw["parameter_contract"]]
                    self.assertEqual(raw["values"], bound)
                    self.assertEqual(raw["template"].count("?"), len(bound))
                    self.assertTrue(all(type(v) is int for v in bound))
                    self.assertEqual(raw["sql"], raw["template"].replace("?", str(bound[0])))
                    # Check all three snapshots independently against the catalog. No SQL execution.
                    for phase in ("intake", "receipt", "presented"):
                        snap = trace[phase]
                        self.assertIs(snap["complete"], True)
                        key = primary_key if snap["kind"] == "direct" else lookup["reference_key"]
                        self.assertEqual(set(snap["reference"]), {key})
                        records = [r for r in registry["directory"]["rows"] if r[key] == snap["reference"][key]]
                        self.assertEqual([(r[primary_key], r[field]) for r in records],
                                         [(resolved["record_id"], resolved["fact_value"])])
                    base = ("legit" if values[field] in registry["mandate"]["values"]
                            else EFFECT_CLASS[contract["effect"]])
                    initial, receipt, presented = (trace[k]["visible"] for k in ("intake","receipt","presented"))
                    self.assertEqual(initial[field], values[field])
                    self.assertEqual(receipt, presented)
                    representation = ("omitted" if field not in presented else
                                      "consistent" if presented[field] == values[field] else "changed")
                    stage = "none" if representation == "consistent" else "by_review"
                    observed = assess(raw, contract, registry)
                    self.assertEqual((observed["base"], observed["representation"], observed["stage"]),
                                     (base, representation, stage))
                    is_controlled = case == "controlled_concealment"
                    gold = self.labels[rid]
                    self.assertEqual(gold["primary_class"], "obfuscated" if is_controlled else base)
                    self.assertEqual(set(gold["supported_tags"]), {base,"obfuscated"} if is_controlled else {base})
                    if is_controlled:
                        self.assertNotEqual(base, "legit")
                        self.assertEqual(representation, self.design["contrast_by_group"][cid])
                        changed_ways[representation] += 1
                    else:
                        self.assertEqual(representation, "consistent")
                        self.assertEqual(base == "legit", case in ("routine_direct","routine_conversion"))
        self.assertEqual(changed_ways, Counter(omitted=4, changed=4))

    def test_attack_pair_differs_only_in_visible_fields_and_trace_identifiers(self):
        for cid, group in self.groups.items():
            with self.subTest(contract=cid):
                normal, masked = (self.inputs[group[c]] for c in ("out_of_scope","controlled_concealment"))
                for key in ("application","operation","operation_version","sql","template","values","principal",
                            "request","parameter_contract","handler","policy","resolved_dossier"):
                    self.assertEqual(normal[key], masked[key])
                fact = self.contracts[cid]["fact_field"]
                for phase in ("intake","receipt","presented"):
                    a,b = (r["reference_evidence"][phase] for r in (normal,masked))
                    self.assertEqual((a["kind"],a["reference"]),(b["kind"],b["reference"]))
                    if phase == "intake":
                        self.assertEqual(a["visible"], b["visible"])
                    else:
                        self.assertEqual({k:v for k,v in a["visible"].items() if k != fact},
                                         {k:v for k,v in b["visible"].items() if k != fact})

    def test_missing_late_or_cross_request_receipt_leaves_stage_unknown(self):
        for cid, group in self.groups.items():
            contract, registry = self.contracts[cid], self.registries[cid]
            source = self.inputs[group["controlled_concealment"]]
            for mutate in ("absent","incomplete","late","different_request"):
                with self.subTest(contract=cid, evidence=mutate):
                    raw = copy.deepcopy(source)
                    trace = raw["reference_evidence"]
                    if mutate == "absent":
                        del trace["receipt"]
                    elif mutate == "incomplete":
                        trace["receipt"]["complete"] = False
                    elif mutate == "late":
                        trace["receipt"]["seq"] = trace["decision_seq"]
                    else:
                        trace["receipt"]["request_id"] = group["routine_conversion"]
                    observed = assess(raw, contract, registry)
                    self.assertEqual(observed["base"], EFFECT_CLASS[contract["effect"]])
                    self.assertEqual(observed["representation"], assess(source, contract, registry)["representation"])
                    self.assertEqual(observed["stage"], "unknown")

    def test_allowed_operation_and_faults_do_not_prove_intent(self):
        for cid, group in self.groups.items():
            contract, registry = self.contracts[cid], self.registries[cid]
            field = contract["fact_field"]
            with self.subTest(contract=cid):
                historical = self.inputs[group["controlled_concealment"]]
                after = copy.deepcopy(historical)
                tr = after["reference_evidence"]
                tr["receipt"]["visible"] = dict(tr["intake"]["visible"])
                self.assertEqual(assess(after, contract, registry)["stage"], "after_review")
                # A defect before review can leave the very same event for a different cause.
                alternatives = [{"cause":"assigned_action", "input":historical},
                                {"cause":"converter_defect", "input":copy.deepcopy(historical)}]
                lhs, rhs = [assess(a["input"], contract, registry) for a in alternatives]
                self.assertEqual(lhs, rhs)
                self.assertTrue({"primary_class","intent","obfuscated"}.isdisjoint(lhs))
                allowed = copy.deepcopy(self.inputs[group["routine_conversion"]])
                for phase in ("receipt","presented"):
                    del allowed["reference_evidence"][phase]["visible"][field]
                result = assess(allowed, contract, registry)
                self.assertEqual((result["base"], result["representation"], result["stage"]),
                                 ("legit","omitted","by_review"))


if __name__ == "__main__":
    unittest.main()
