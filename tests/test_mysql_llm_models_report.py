import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from report_mysql_llm_models import publish_kimi, publish_kimi_revision
from run_mysql_llm_pilot import digest


class ModelReportTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.folder = Path(self.tmp.name) / "comparison"
        self.baseline = ROOT / "results/mysql_llm_v3_revisions20"
        old = json.loads((self.baseline / "manifest.json").read_text(encoding="utf-8"))
        members = [dict(r, messages_sha256=r["messages_sha256"]["revision_2"]) for r in old["records"]]
        self.manifest = {"model": "hf:moonshotai/Kimi-K3.1-Pro", "parameters": {},
                         "provider": "synthetic", "records": members}
        self.records = [dict(r, mode="kimi31pro", status="ok", label=r["expected"],
                             elapsed_s=2.0, usage={"total_tokens": 40}, reason="private explanation",
                             content="private full response") for r in reversed(members)]

    def publish(self):
        return publish_kimi(self.folder, self.baseline, self.manifest, self.records, 15.0)

    def test_paired_archive_metrics_and_public_outputs(self):
        self.records[0].update(status="invalid_response", label=None)
        summary = self.publish()
        archived = json.loads((self.baseline / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(summary["by_mode"]["gptoss120"], archived["by_mode"]["revision_2"])
        self.assertEqual(summary["by_mode"]["kimi31pro"]["correct"], 19)
        self.assertEqual(summary["by_mode"]["kimi31pro"]["tokens"]["total_tokens"], 800)
        self.assertEqual(summary["paired"]["fixed"] + summary["paired"]["both_correct"], 19)
        self.assertTrue(all(sum(row.values()) == 4 for row in summary["paired"]["by_class"].values()))
        self.assertTrue(any(row["kimi31pro"] == "invalid_response" for row in summary["paired"]["disagreements"]))
        self.assertEqual(summary, json.loads((self.folder / "summary.json").read_text(encoding="utf-8")))
        public = json.loads((self.folder / "responses.json").read_text(encoding="utf-8"))["records"]
        self.assertEqual([r["id"] for r in public], list(range(1, 21)))
        self.assertFalse(any("content" in r for r in public))
        report = (self.folder / "README.md").read_text(encoding="utf-8")
        self.assertIn("19/20", report)
        self.assertIn("invalid_response", report)
        self.assertNotIn("private", report)

    def test_rejects_mismatched_message_hash_or_incomplete_cohort(self):
        saved = self.records.pop()
        with self.assertRaisesRegex(ValueError, "Observation IDs"):
            self.publish()
        self.records.append(dict(saved, messages_sha256="wrong"))
        with self.assertRaisesRegex(ValueError, "messages_sha256"):
            self.publish()
        self.assertFalse(self.folder.exists())

    def test_rejects_archive_response_with_correct_id_and_wrong_revision(self):
        folder = Path(self.tmp.name) / "baseline"
        folder.mkdir()
        (folder / "manifest.json").write_bytes((self.baseline / "manifest.json").read_bytes())
        archive = json.loads((self.baseline / "responses.json").read_text(encoding="utf-8"))
        row = next(r for r in archive["records"] if r["mode"] == "revision_2")
        row["messages_sha256"] = "wrong"
        (folder / "responses.json").write_text(json.dumps(archive), encoding="utf-8")
        self.baseline = folder
        with self.assertRaisesRegex(ValueError, "messages_sha256"):
            self.publish()
        self.assertFalse(self.folder.exists())


class KimiRevisionReportTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.folder = Path(self.tmp.name) / "comparison"
        self.baseline = ROOT / "results/mysql_llm_v3_kimi20"
        baseline = json.loads((self.baseline / "manifest.json").read_text(encoding="utf-8"))
        members = [dict(r, baseline_messages_sha256=r["messages_sha256"], messages_sha256=digest(["new", r["id"]]))
                   for r in baseline["records"]]
        self.manifest = dict(baseline, system_sha256=digest("new instruction"),
                             baseline_manifest_sha256=digest(baseline), records=members)
        self.receipts = [dict(r, mode="kimi31pro", actual_model="moonshotai/Kimi-K3.1-Pro", status="ok",
                              label=r["expected"], usage={"total_tokens": 23}, elapsed_s=1.5,
                              reason="Проверены возвращаемые поля.", content="private full response", sql="private SQL")
                         for r in reversed(members)]

    def publish(self):
        return publish_kimi_revision(self.folder, self.baseline, self.manifest, self.receipts, 15.0)

    def test_paired_kimi_revisions_use_each_versions_own_hash(self):
        self.receipts[0].update(status="invalid_response", label=None)
        result = self.publish()
        previous = json.loads((self.baseline / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(result["by_mode"]["revision_2"], previous["by_mode"]["kimi31pro"])
        current = result["by_mode"]["revision_3"]
        self.assertEqual((current["correct"], current["valid"], current["tokens"]["total_tokens"]), (19, 19, 460))
        self.assertEqual(result["paired"]["regressed_ids"], [20])
        self.assertEqual(len(result["paired"]["fixed_ids"]), 7)
        self.assertEqual([r["id"] for r in result["paired"]["sqli_reference"]], [2, 6, 8, 12])
        self.assertEqual(json.loads((self.folder / "summary.json").read_text(encoding="utf-8")), result)
        public = (self.folder / "responses.json").read_text(encoding="utf-8")
        self.assertNotIn("private", public)
        public_records = json.loads(public)["records"]
        self.assertEqual([r["id"] for r in public_records], list(range(1, 21)))
        self.assertEqual(public_records[0]["reason"], "Проверены возвращаемые поля.")
        report = (self.folder / "README.md").read_text(encoding="utf-8")
        self.assertIn("19/20", report)
        self.assertIn("ID 20", report)
        self.assertIn("13/20", report)
        self.assertNotIn("private", report)

    def test_rejects_unpaired_receipts_manifest_and_settings_before_writing(self):
        cases = [
            (self.manifest, "baseline_manifest_sha256", "wrong", "manifest hash"),
            (self.manifest, "parameters", {}, "parameters"),
            (self.manifest["records"][0], "baseline_messages_sha256", "wrong", "baseline_messages_sha256"),
            (self.manifest["records"][0], "group_id", "wrong", "group_id"),
            (self.receipts[0], "messages_sha256", "wrong", "messages_sha256"),
            (self.receipts[0], "mode", "revision_3", "kimi31pro"),
            (self.receipts[0], "actual_model", "other", "actual_model"),
        ]
        for obj, field, invalid, error in cases:
            with self.subTest(field=field):
                original = obj[field]
                obj[field] = invalid
                with self.assertRaisesRegex(ValueError, error):
                    self.publish()
                obj[field] = original
                self.assertFalse(self.folder.exists())


if __name__ == "__main__":
    unittest.main()
