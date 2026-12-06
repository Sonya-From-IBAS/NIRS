import copy
import sys
import unittest
if __package__:
    from .archived_release import historical_snapshot
else:
    from archived_release import historical_snapshot
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import prepare_mysql_study_training as study
from mysql_study_training_features import study_contract_key, study_features, training_contracts


@historical_snapshot("corpus")
class StudyTrainingCohortTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        source = study.source_rows()
        cls.sources = {r["id"]: r for r in source}
        cls.planned = study.assignments(source)
        cls.contracts = training_contracts()

    def test_assignment_membership_and_quota_reproduce_independently_of_order(self):
        self.assertEqual(study.digest(study.pack(self.planned)), study.FROZEN_ASSIGNMENTS)
        self.assertEqual(study.assignments(list(reversed(self.sources.values()))), self.planned)
        self.assertEqual({a["source_id"] for a in self.planned}, set(self.sources))
        for block in study.BLOCKS:
            for legitimate in (False, True):
                counts = Counter(a["availability"] for a in self.planned if a["block"] == block and
                                 (self.sources[a["source_id"]]["reference"]["supported_class"] == "legit") == legitimate)
                self.assertEqual(counts, {"full": 420, "partial": 140, "absent": 140})
        historical = [a for a in self.planned if a["id"] == a["source_id"]]
        self.assertEqual(len(historical), 700)
        self.assertTrue(all(a["availability"] == "absent" and a["cause"] == "archival" for a in historical))

    def test_collision_controls_preserve_whole_observed_input_and_separate_independent_causes(self):
        for group, base in study.WITNESSES.items():
            members = [r for r in self.planned if r["witness_group"] == group and
                       self.sources[r["source_id"]]["reference"]["supported_class"] != "legit"]
            self.assertEqual({r["cause"] for r in members}, {"controlled", "technical_fault"})
            self.assertEqual({r["block"] for r in members}, {base, "obfuscated"})
            inputs = []
            for r in members:
                raw = self.sources[r["input_source_id"]]["input"]
                contract = self.contracts[study_contract_key(raw)]
                immutable = copy.deepcopy(raw)
                trace = study.render_trace(raw, contract, r)
                rendered = dict(raw, reference_evidence=trace, request_id=trace["request_id"])
                facts = study_features(rendered, contract)
                self.assertEqual((facts["reference.outside_mandate"], facts["reference.field_omitted"],
                                  facts["reference.by_review"]), (1, 1, 1))
                self.assertEqual(raw, immutable)
                inputs.append(study.without_correlation(rendered))
            self.assertEqual(inputs[0], inputs[1])

    def test_lost_receipt_masks_stage_but_preserves_final_field_and_access(self):
        assignment = next(a for a in self.planned if a["missing_snapshot"] == "receipt" and a["cause"] == "controlled")
        raw = self.sources[assignment["input_source_id"]]["input"]
        contract = self.contracts[study_contract_key(raw)]
        trace = study.render_trace(raw, contract, assignment)
        emitted = {k: v for k, v in trace.items() if k != "receipt"}
        features = study_features(dict(raw, reference_evidence=emitted, request_id=trace["request_id"]), contract)
        self.assertEqual((features["reference.outside_mandate"], features["reference.representation_known"],
                          features["reference.stage_known"]), (1, 1, 0))
        self.assertEqual(features["reference.field_changed"] + features["reference.field_omitted"], 1)

    def test_artifacts_depend_on_the_pinned_assignment_bytes(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            for data in (None, b"tampered"):
                if data:
                    (path / "assignments.jsonl.gz").write_bytes(data)
                with self.assertRaisesRegex(ValueError, "freeze"):
                    study.build(path)
                self.assertFalse((path / "manifest.json").exists())


if __name__ == "__main__":
    unittest.main()
