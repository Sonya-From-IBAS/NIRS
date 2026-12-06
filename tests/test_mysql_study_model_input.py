import sys
import unittest
if __package__:
    from .archived_release import historical_snapshot
else:
    from archived_release import historical_snapshot
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from mysql_corpus_design import read_gz
from mysql_study_model_input import fit_study_encoder, study_matrices
from mysql_study_training_features import training_contracts
from prepare_mysql_study_training import OUT


@historical_snapshot("study")
class StudyMatrixTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        examples = read_gz(OUT / "observations.jsonl.gz")
        cls.cases = [r["input"] for r in examples if "presented" in r["input"].get("reference_evidence", {})][:3]
        cls.contracts = training_contracts()

    def test_stripping_journal_reproduces_baseline_even_for_wrapped_records(self):
        for with_text in (True, False):
            with self.subTest(with_text=with_text):
                encoder = fit_study_encoder(self.cases, with_text=with_text)
                raw = self.cases[0]
                stripped = {k:v for k,v in raw.items() if k not in ("reference_evidence", "request_id")}
                rows = [{"input": raw, "target": "injected", "features": {"wrong": True}}, stripped]
                batch = study_matrices(rows, self.contracts, encoder)
                self.assertEqual((batch.without_journal[0] != batch.without_journal[1]).nnz, 0)
                self.assertEqual((batch.with_journal[:, :-6] != batch.without_journal).nnz, 0)
                self.assertGreater(batch.with_journal[0, -6:].nnz, 0)
                self.assertEqual(batch.with_journal[1, -6:].nnz, 0)
                empty = study_matrices([], self.contracts, encoder)
                self.assertEqual(empty.with_journal.shape, (0, batch.with_journal.shape[1]))


if __name__ == "__main__":
    unittest.main()
