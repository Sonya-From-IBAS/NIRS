import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import joblib

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))

from prepare_mysql_joint_split import LABELS
from train_mysql_grouped import SETTINGS, check_disjoint, choose_models, encode, infer, masked_text, metrics, predict, predictions


class GroupedTrainingTests(unittest.TestCase):
    def test_all_three_families_fit_two_stages_and_round_trip(self):
        def examples(split):
            records = []
            for label_index, label in enumerate(LABELS):
                for i in range(3):
                    records.append(dict(id=f"{split}-{label}-{i}", group=f"{split}-{label}",
                        target=label, supported_tags=[label], input=dict(sql="SELECT 1", template="SELECT ?"),
                        features=dict(sql_structure={"length":label_index+1},template_structure={},structure_delta={},
                                      parameters={"count":1},context={"fixture":i})))
            return records
        train, validation = examples("fit"), examples("selection")
        # One candidate per family suffices to cover estimator and serialization interfaces.
        with patch("train_mysql_grouped.VIEWS", (("full_context",True),)), patch.dict(SETTINGS, {
                "RandomForest":[{"n_estimators":4}], "LogisticRegression":[{"C":1.0}], "LinearSVC":[{"C":1.0}]}):
            models, _ = choose_models(train,validation)
        self.assertEqual(set(models), set(SETTINGS))
        with TemporaryDirectory() as tmp:
            for method,bundle in models.items():
                self.assertEqual(set(bundle["gate"].classes_),{0,1})
                self.assertEqual(set(bundle["typer"].classes_),set(LABELS)-{"legit"})
                path = Path(tmp)/(method+".joblib")
                joblib.dump(bundle,path)
                self.assertEqual(predict(bundle,validation),predict(joblib.load(path),validation))
                bare = [{"input": r["input"], "features": r["features"]} for r in validation]
                self.assertEqual(infer(bundle,bare),infer(bundle,validation))
                self.assertEqual([x["predicted_class"] for x in infer(bundle,bare)],
                                 [x["prediction"] for x in predict(bundle,validation)])
                raw = dict(sql="SELECT 9",template="SELECT ?",values=[9],
                           parameter_contract=[dict(name="value",type="INT")])
                self.assertEqual(infer(bundle,[raw]),infer(bundle,[dict(input=raw, target="fake")]))
                self.assertEqual(set(infer(bundle,[raw])[0]),
                                 {"gate_score","gate_prediction","type_if_flagged","predicted_class"})

    def test_mask_and_training_vocabulary_are_frozen(self):
        self.assertEqual(masked_text("SELECT a FROM offices WHERE b = 'Paris'"),
                         masked_text("SELECT renamed FROM places WHERE code = 'Seoul'"))
        self.assertEqual(masked_text("SELECT {code}", True), masked_text("SELECT ?", True))
        def row(feature, sql, oid):
            return dict(id=oid, group=oid, input=dict(sql=sql, template="SELECT ?"),
                        features=dict(sql_structure={feature:1.0}, template_structure={}, structure_delta={}))
        train = [row("known","SELECT 5","a"),row("known","SELECT 9","b")]
        held = [row("validation_only","SELECT DISTINCT 8","c")]
        transform, a = encode(train,"sql_template",True)
        fitted, b = encode(held,"sql_template",True,transform)
        self.assertIs(fitted,transform)
        self.assertEqual(a.shape[1],b.shape[1])
        self.assertNotIn("sql_structure.validation_only",fitted["vector"].vocabulary_)
        self.assertNotIn("S:DISTINCT",fitted["tfidf"].vocabulary_)
        self.assertEqual(b[0,fitted["vector"].vocabulary_["sql_structure.known"]],0)
        with self.assertRaises(ValueError):
            check_disjoint(train,[dict(held[0],group="a")])

    def test_gate_errors_and_acceptable_secondary_tag(self):
        rows = [dict(id=str(i),group="g",target=label,supported_tags=[label]) for i,label in enumerate(LABELS)]
        by_label = {r["target"]:r for r in rows}
        by_label["obfuscated"]["supported_tags"].append("privilege")
        # A missed SQLi and a correct gate with a valid secondary type.
        score = [0 if r["target"] in ("legit","sqli") else 1 for r in rows]
        types = ["privilege" if r["target"] in ("legit","obfuscated") else r["target"] for r in rows]
        result = metrics(predictions(rows,"test",score,types,0.5))
        self.assertEqual(result["per_class"]["sqli"]["recall"],0.0)
        self.assertEqual(result["per_class"]["sqli"]["type_recall_given_true_attack"],1.0)
        self.assertEqual(result["per_class"]["obfuscated"]["gate_recall"],1.0)
        self.assertEqual(result["per_class"]["obfuscated"]["type_recall_given_true_attack"],0.0)
        self.assertEqual(result["gate"]["recall"],0.75)
        self.assertEqual(result["type_accuracy_given_true_attack"],0.75)
        self.assertEqual(result["accuracy"],0.6)
        self.assertEqual(result["acceptable_accuracy"],0.8)
        self.assertEqual(result["per_class"]["privilege"]["fpr"],0.25)
