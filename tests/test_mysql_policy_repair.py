import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import joblib


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
import train_mysql_policy_repair as repair


class PolicyInferenceTests(unittest.TestCase):
    def test_route_never_reads_labels_and_preserves_order(self):
        baseline, joint = object(), {"base_view": "sql_template_parameters"}
        bundle = {"baseline": baseline, "joint": joint}
        rows = [dict(sql="SELECT 1", template="SELECT 1", comparisons=n) for n in (0, 1, 0, 3, 5)]

        def features(data):
            return {"evidence.comparisons": data["comparisons"], "evidence.uncompared_clauses": int(data["comparisons"] == 5)}

        def which_model(model, batch):
            return [(model is joint, r.get("input", r)["comparisons"]) for r in batch]

        with patch.object(repair, "policy_features", side_effect=features), \
                patch.object(repair.grouped, "infer", side_effect=which_model):
            self.assertEqual(repair.infer_repaired(bundle, rows),
                             [(False, 0), (True, 1), (False, 0), (True, 3), (False, 5)])
            self.assertEqual(repair.infer_repaired(bundle, []), [])

    def test_old_field_paths_do_not_enter_new_joint_model(self):
        raw = {"input": {"sql":"SELECT 1", "template":"SELECT 1"},
               "features": {"parameters": {"slots":0}, "context": {"old.field|old.policy":7}}}
        prepared = repair.portable_record(raw)
        self.assertEqual(prepared["features"]["context"], {})
        self.assertEqual(raw["features"]["context"], {"old.field|old.policy":7})
        self.assertEqual(prepared["features"]["parameters"], raw["features"]["parameters"])
        self.assertEqual(repair.portable_record(raw, "sql_template")["features"]["parameters"], {})

    def test_roundtrip_real_estimators_on_unlabeled_inputs(self):
        labels = ["legit", "sqli", "privilege", "exfiltration", "obfuscated"]
        rows = []
        for i in range(3):
            for label in labels:
                data = {"sql": f"SELECT {i + 1}", "template": "SELECT 1"}
                if label != "sqli":
                    data.update(request={"row_scope": i}, policy={"permitted_scopes": [i if label == "legit" else i+1]})
                rows.append(dict(input=data, target=label))
        config = dict(view="sql_template", tfidf=True, parameters={"C": 1.0, "class_weight":"balanced"}, threshold=0.)
        joint = repair.fit_joint(rows, "LogisticRegression", config)
        bundle = {"baseline":joint, "joint":joint}
        batch = [r["input"] for r in rows]
        first = repair.infer_repaired(bundle, batch)
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"bundle.joblib"
            joblib.dump(bundle, path)
            self.assertEqual(first, repair.infer_repaired(joblib.load(path), batch))
        self.assertEqual(len(first), len(rows))
        self.assertTrue(all(r["predicted_class"] in labels for r in first))


if __name__ == "__main__":
    unittest.main()
