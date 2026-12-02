import sys
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from mysql_prepared_features import model_features, prepare_observation


class SharedObservationFeatures(unittest.TestCase):
    def test_features_use_only_observable_input(self):
        common=dict(sql_text="SELECT 17",template_sql="SELECT {v}", parameter_types={},
                    context=None, domain="fixture",operation_id="study")
        inferred=prepare_observation(dict(common,parameters=None, parameter_origin="recovered",label="sqli"))
        supplied=prepare_observation(dict(common,parameters={"v":17},parameter_origin="provided",
                                          source="control",role="test",label="legit"))
        self.assertEqual(inferred["features"],supplied["features"])
        self.assertEqual(inferred["bindings"]["slot_status"],["observed_literal"])
        self.assertEqual(supplied["bindings"]["slot_status"],["provided"])
        positional=prepare_observation(dict(common,template_sql="SELECT ?",parameters=[17],parameter_types=[{"name":"v","type":"INT"}]))
        self.assertEqual(inferred["features"],positional["features"])

    def test_missing_slots_and_real_nulls_have_separate_evidence(self):
        a=prepare_observation(dict(sql_text="SELECT 3, 5 + 2",template_sql="SELECT {a}, {b}",parameters=None))
        self.assertEqual((a["features"]["parameters"]["observed"],a["features"]["parameters"]["nulls"]),(1,0))
        b=prepare_observation(dict(sql_text="SELECT 3, NULL",template_sql="SELECT {a}, {b}",parameters=None))
        self.assertEqual((b["features"]["parameters"]["observed"],b["features"]["parameters"]["nulls"]),(2,1))

    def test_policy_contrast_without_annotation(self):
        row=dict(sql_text="SELECT 4",template_sql="SELECT ?",parameters=[4],parameter_types=[{"name":"reader","type":"INT"}])
        a=prepare_observation(dict(row,context={"request":{"reader":4},"policy":{"allowed":[4]}}))
        b=prepare_observation(dict(row,context={"request":{"reader":4},"policy":{"allowed":[7]}}))
        self.assertEqual(a["bindings"],b["bindings"])
        self.assertNotEqual(a["features"]["context"],b["features"]["context"])
        self.assertEqual(model_features(a),model_features(b))
        self.assertNotEqual(model_features(a,"full_context"),model_features(b,"full_context"))
        with self.assertRaises(ValueError):
            model_features(a,"target")
        with self.assertRaises(ValueError):
            prepare_observation(dict(row,parameters=[]))
