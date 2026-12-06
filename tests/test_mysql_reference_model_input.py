import json
import sys
import unittest
if __package__:
    from .archived_release import historical_snapshot
else:
    from archived_release import historical_snapshot
from pathlib import Path
from unittest.mock import patch

from scipy.sparse import isspmatrix_csr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import mysql_reference_model_input as reference
from train_mysql_grouped import encode
from train_mysql_policy_repair import portable_record


@historical_snapshot("obfuscation")
class ReferenceMatrixTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        pilot = ROOT / "data/pilots/mysql_obfuscation_v2"
        cls.contracts = {c["id"]: c for c in json.loads((pilot / "contracts.json").read_bytes())["contracts"]}
        cls.registries = json.loads((pilot / "registries.json").read_bytes())
        observations = [json.loads(line) for line in (pilot / "observations.jsonl").read_bytes().splitlines()]
        by_id = {row["id"]: row["input"] for row in observations}
        group = next(iter(json.loads((pilot / "assignments.json").read_bytes())["groups"].values()))
        cls.contrast = [by_id[group[key]] for key in ("out_of_scope", "controlled_concealment")]

    def bundle(self, text):
        # Fit only the prefix encoders on separate benign SQL shapes. Stage
        # vocabularies differ, as they do when the typer sees only training attacks.
        records = [portable_record({"sql": sql, "template": sql}) for sql in
                   ("SELECT a", "SELECT b", "SELECT DISTINCT c", "SELECT DISTINCT d")]
        gate, _ = encode(records, "full_context", text)
        typer, _ = encode(records[:2], "full_context", text)
        return {"joint": {"base_view": "sql_template_parameters", "view": "full_context",
                          "tfidf": text, "gate_encoder": gate, "type_encoder": typer}}

    def test_estimators_receive_distinct_suffix_and_exact_frozen_prefix(self):
        for text in (False, True):
            with self.subTest(tfidf=text):
                bundle = self.bundle(text)
                batch = reference.prepare_model_input(bundle, iter(self.contrast), self.contracts, self.registries)
                width = len(batch.feature_names)
                records = [portable_record(raw) for raw in self.contrast]
                self.assertGreater((batch.reference[0] != batch.reference[1]).nnz, 0)
                for matrix, stage in ((batch.gate, "gate_encoder"), (batch.typer, "type_encoder")):
                    self.assertTrue(isspmatrix_csr(matrix))
                    _, expected = encode(records, "full_context", text, fitted=bundle["joint"][stage])
                    self.assertEqual((matrix[:, :-width] != expected).nnz, 0)
                    self.assertEqual((matrix[:, -width:] != batch.reference).nnz, 0)
                    self.assertEqual((expected[0] != expected[1]).nnz, 0)
                    self.assertGreater((matrix[0] != matrix[1]).nnz, 0)
                empty = reference.prepare_model_input(bundle, [], self.contracts, self.registries)
                self.assertEqual(empty.gate.shape, (0, batch.gate.shape[1]))
                self.assertEqual(empty.typer.shape, (0, batch.typer.shape[1]))

    def test_untrusted_wrapper_and_targets_are_never_model_inputs(self):
        bundle = self.bundle(True)
        raw = self.contrast[0]
        wrapper = {"input": raw, "features": {"malformed": True}, "target": "obfuscated",
                   "supported_tags": ["obfuscated"], "id": "irrelevant"}
        matrix = reference.prepare_model_input(bundle, [raw, wrapper], self.contracts, self.registries)
        self.assertEqual((matrix.gate[0] != matrix.gate[1]).nnz, 0)
        self.assertEqual((matrix.typer[0] != matrix.typer[1]).nnz, 0)

    def test_legacy_inference_distinguishes_absent_and_partial_journals(self):
        inputs = [dict(sql="SELECT 1", template="SELECT 1"),
                  dict(sql="SELECT 2", template="SELECT 2", reference_evidence=None)]
        rows = [inputs[0], {"input": inputs[1], "features": {"untrusted": True}}]
        with patch.object(reference, "infer_repaired", return_value=["frozen"]) as frozen:
            self.assertEqual(reference.infer_legacy({}, iter(rows)), ["frozen"])
            frozen.assert_called_once_with({}, inputs)
            for trace in ({}, "bad", self.contrast[0]["reference_evidence"]):
                with self.assertRaises(ValueError):
                    reference.infer_legacy({}, [*rows, {"reference_evidence": trace}])
            frozen.assert_called_once()


if __name__ == "__main__":
    unittest.main()
