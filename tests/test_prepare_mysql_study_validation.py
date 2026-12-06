import json
import sys
import unittest
if __package__:
    from .archived_release import historical_snapshot
else:
    from archived_release import historical_snapshot
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import prepare_mysql_study_validation as study
from mysql_corpus_design import digest, pack, read_gz


class ValidationCohortTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.planned = study.assignments()

    def test_schedule_precedes_observations_and_preserves_every_family_quota(self):
        self.assertEqual(digest(pack(self.planned)), study.FROZEN_ASSIGNMENTS)
        grouped = defaultdict(list)
        for r in self.planned:
            grouped[r["application"],r["block"],r["permitted"]].append(r)
        self.assertEqual(len(grouped),18)
        for (app, _, _), rows in grouped.items():
            spec = next(f for f in study.families() if f["application"] == app)
            self.assertEqual(Counter(r["availability"] for r in rows),{"full":30,"partial":10,"absent":10})
            self.assertEqual(Counter(r["difficulty"] for r in rows),dict(zip(study.LEVELS,spec["pairs_by_difficulty"])))

    @historical_snapshot("study")
    def test_counterfactual_witnesses_are_fully_paired_and_grouped(self):
        inputs = {r["id"]:r["input"] for r in read_gz(study.OUT/"observations.jsonl.gz")}
        ref = read_gz(study.OUT/"references.jsonl.gz")
        witness = defaultdict(list)
        for r in ref:
            if r["witness_group"] and r["target"] != "legit":
                witness[r["witness_group"]].append(r)
        self.assertEqual(len(witness),6)
        for twins in witness.values():
            a,b = twins
            self.assertEqual({a["cause"],b["cause"]},{"technical_fault","controlled"})
            self.assertEqual(a["group"],b["group"])
            self.assertEqual(study.without_correlation(inputs[a["id"]]), study.without_correlation(inputs[b["id"]]))

    @historical_snapshot("study")
    def test_loss_of_observation_preserves_counterfactual_reference(self):
        inputs = {r["id"]:r["input"] for r in read_gz(study.OUT/"observations.jsonl.gz")}
        references = {r["id"]:r for r in read_gz(study.OUT/"references.jsonl.gz")}
        for r in self.planned:
            raw, reference = inputs[r["id"]], references[r["id"]]
            self.assertTrue({"cause","target","block","case_key","permitted","witness_group"}.isdisjoint(raw))
            self.assertEqual(len(reference["latent_journal_sha256"]),64)
            if r["availability"] == "absent":
                self.assertNotIn("reference_evidence",raw)
            elif r["availability"] == "partial":
                self.assertNotIn(r["missing_snapshot"],raw["reference_evidence"])
            self.assertEqual(raw["sql"],raw["template"].replace("?",str(raw["values"][0])))

    @historical_snapshot("study")
    def test_rebuild_is_byte_identical_and_requires_matching_ledger(self):
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            with self.assertRaisesRegex(ValueError,"frozen"):
                study.build(directory)
            self.assertEqual(study.freeze(directory),study.FROZEN_ASSIGNMENTS)
            manifest = study.build(directory)
            self.assertEqual(json.loads((study.OUT/"manifest.json").read_bytes()),manifest)
            for name in (*manifest["sha256"],"manifest.json"):
                self.assertEqual((study.OUT/name).read_bytes(),(directory/name).read_bytes())


if __name__ == "__main__":
    unittest.main()
