import sys
import unittest
if __package__:
    from .archived_release import historical_snapshot
else:
    from archived_release import historical_snapshot
from pathlib import Path

from scipy.sparse import hstack

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from check_mysql_study_type_transfer import LABELS, measures, training_folds, views
from mysql_corpus_design import read_gz
from mysql_study_model_input import fit_study_encoder
from mysql_study_training_features import study_contract_key, study_features, training_contracts
from prepare_mysql_study_training import OUT
from train_mysql_grouped import encode
from train_mysql_policy_repair import portable_record


class TypeTransferTests(unittest.TestCase):
    def test_group_holds_out_every_context_once_and_keeps_public_sqli_in_fit(self):
        examples = [dict(id="public", group="web/1", study_reference={"role":"train"},
                         input={"application":"Sakila"}, target="sqli")]
        for group in ("ctx/1", "ctx/2"):
            for label in (*LABELS[1:], "legit"):
                examples.append(dict(id=group+label, group=group, target=label,
                                     study_reference={"role":"train"}, input={"application":"context"}))
        observed = []
        for group, fit, held in training_folds(examples):
            self.assertEqual({r["group"] for r in held}, {group})
            self.assertNotIn(group, {r["group"] for r in fit})
            self.assertEqual({r["target"] for r in fit}, set(LABELS))
            self.assertIn("public", {r["id"] for r in fit})
            observed.extend(r["id"] for r in held)
        self.assertEqual(len(observed), len(set(observed)))
        self.assertEqual(set(observed), {r["id"] for r in examples if r["target"] in LABELS[1:]})
        examples[0]["study_reference"]["role"] = "test"
        with self.assertRaises(ValueError):
            list(training_folds(examples))

    @historical_snapshot("study")
    def test_clean_arm_equals_fitting_only_sql_template_parameters_and_appending_facts(self):
        contracts = training_contracts()
        examples = [r["input"] for r in read_gz(OUT/"observations.jsonl.gz")[:16]]
        records = [dict(input=raw, study_features=study_features(raw, contracts[study_contract_key(raw)]))
                   for raw in examples]
        fit, held = records[:10], records[10:]
        encoder = fit_study_encoder(fit)
        fitted, _ = encode([portable_record(r) for r in fit], "sql_template_parameters", True)
        _, clean_sql = encode([portable_record(r) for r in held], "sql_template_parameters", True, fitted)
        ablation = views(held, contracts, encoder)
        independent = hstack([clean_sql, ablation["facts"]], format="csr")
        self.assertEqual((ablation["facts_sql"] != independent).nnz, 0)
        self.assertEqual(ablation["facts"].shape[1], 10)
        self.assertGreater(ablation["full"].shape[1], independent.shape[1])

    def test_conditional_recall_and_false_mask_denominators(self):
        rows = [dict(target="obfuscated", supported_tags=["obfuscated","privilege"], study_reference={}),
                dict(target="privilege", supported_tags=["privilege"], study_reference={"cause":"technical_fault"})]
        result = measures(rows, ["privilege","obfuscated"])
        self.assertEqual(result["classes"]["obfuscated"], dict(support=1,predicted=1,correct=0,precision=0,recall=0,f1=0))
        self.assertEqual(result["ordinary_called_obfuscated"], 1)
        self.assertEqual(result["technical_faults_called_obfuscated"], 1)
        self.assertEqual(result["obfuscated_acceptable"], 1)
        self.assertIsNone(result["classes"]["sqli"]["recall"])
        self.assertIsNone(result["classes"]["sqli"]["precision"])


if __name__ == "__main__":
    unittest.main()
