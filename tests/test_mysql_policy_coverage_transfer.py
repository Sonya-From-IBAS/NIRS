import gzip
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from mysql_policy_coverage_rule import alternate_policy
from mysql_study_model_input import fit_study_encoder
from mysql_study_training_features import study_contract_key, study_features, training_contracts
from mysql_study_transfer_candidates import observation_flags
from run_mysql_policy_coverage_transfer import feature_views, fold_inputs, paired_results


def slot(id_, group, target="obfuscated"):
    return dict(id=id_, group=group, target=target, input={"policy":1}, supported_tags=[target],
                study_reference={"role":"train"})


class CoverageTransferTests(unittest.TestCase):
    def test_equal_slot_replacement_and_group_isolation(self):
        a, b, c = slot("a","A"), slot("b","B"), slot("c","C")
        changes = {r["id"]:dict(r,input={"policy":2}) for r in [a,c]}
        fit, indices = fold_inputs([a,b], [c], changes)
        self.assertEqual(fit, [changes["a"], b])
        self.assertEqual(indices, [0])
        self.assertEqual(a["input"], {"policy":1})
        for fit, held, alt in (([a], [a], {}), ([a], [dict(c,group="A")], {}),
                               ([a,b], [c], {"a":dict(a,id="wrong")}),
                               ([a], [slot("x","C","legit")], {})):
            with self.assertRaises(ValueError):
                fold_inputs(fit, held, alt)

    def test_pairs_distinguish_disagreements_from_gains_and_losses(self):
        rows = [slot("a", "A"), slot("b", "B", "privilege"), slot("c", "C", "exfiltration")]
        out = paired_results(rows, ["privilege", "privilege", "privilege"],
                             ["obfuscated", "obfuscated", "obfuscated"])
        self.assertEqual((out["changed"], out["gained"], out["lost"]), (3,1,1))

    def test_raw_policy_updates_portable_block_but_restores_all_ten_facts(self):
        catalog = training_contracts()
        with gzip.open(ROOT/"data/scenarios/mysql_reference_study_v1/train/observations.jsonl.gz","rt",
                       encoding="utf-8") as events:
            for record in map(json.loads, events):
                raw = record["input"]
                rule = catalog[study_contract_key(raw)]
                facts = study_features(raw, rule)
                if (rule["rule"] in {"membership","ceiling"} and observation_flags(raw) == (1,1)
                        and facts["reference.outside_mandate"] == 1):
                    break
            else:
                self.fail("No covered training observation")
        base = dict(input=raw,study_features=facts)
        alt = dict(base,input=dict(raw,policy=alternate_policy(raw["policy"],rule)))
        encoder = fit_study_encoder([base,base])
        views = feature_views([base,alt],catalog,encoder)
        for equal in ("facts","facts_parameters"):
            self.assertEqual((views[equal][0] != views[equal][1]).nnz, 0)
        self.assertGreater((views["corrected"][0] != views["corrected"][1]).nnz, 0)
        corrupt = dict(alt,study_features=dict(facts,**{"reference.outside_mandate":0}))
        with self.assertRaisesRegex(ValueError, "Derived contract"):
            feature_views([corrupt],catalog,encoder)


if __name__ == "__main__":
    unittest.main()
