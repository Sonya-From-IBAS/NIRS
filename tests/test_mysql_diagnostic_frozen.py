import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mysql_diagnostic_frozen import METHODS, REFERENCE_FIELDS, predict


class FrozenInferenceTests(unittest.TestCase):
    def setUp(self):
        gate = SimpleNamespace(classes_=[0, 1], n_features_in_=1, decision_function=lambda x:x[:, 0])
        typer = SimpleNamespace(n_features_in_=1, predict=lambda x:np.asarray(["sqli", "privilege", "obfuscated"]))
        self.bundles = {method:dict(gate=gate, typer=typer, gate_encoder="gate", type_encoder="typer", threshold=0.5)
                        for method in METHODS}

    def test_incoming_order_both_encoders_and_exact_threshold(self):
        calls = []

        def build(inputs, encoder):
            calls.append(encoder)
            return SimpleNamespace(with_journal=np.asarray([[r["score"]] for r in inputs]))

        result = predict(self.bundles, [{"score":.51}, {"score":.49}, {"score":.5}], build)
        self.assertEqual(calls, ["gate","typer"] * 3)
        for rows in result.values():
            self.assertEqual([r["prediction"] for r in rows], ["sqli","legit","obfuscated"])
            self.assertEqual([r["type_if_flagged"] for r in rows], ["sqli","privilege","obfuscated"])

    def test_blocks_reference_metadata_before_feature_building(self):
        for field in sorted(REFERENCE_FIELDS):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "unlabeled"):
                predict(self.bundles, [{field:"anything"}], lambda *args:self.fail("Forbidden input reached encoder"))


if __name__ == "__main__":
    unittest.main()
