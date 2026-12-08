import sys
import tempfile
import unittest
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import run_mysql_llm_kimi as kimi


class KimiRevisionTest(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        root = Path(scratch.name)
        paths = patch.multiple(kimi, OUT=root / "baseline", OUT3=root / "candidate", PROMPT3=root / "prompt.md")
        paths.start()
        self.addCleanup(paths.stop)
        kimi.PROMPT3.write_text("outside\n```text\nnew system\n```\noutside\n", encoding="utf-8")
        self.replay = []
        for i in range(1, 21):
            messages = [{"role": "system", "content": "old system"}, {"role": "user", "content": "demo"},
                        {"role": "assistant", "content": "label"}, {"role": "user", "content": f"item {i}"}]
            row = {"id": i, "group_id": f"group-{i}", "expected": "legit", "sql_sha256": kimi.digest(f"item {i}"),
                   "mode": kimi.MODEL["name"], "messages_sha256": kimi.digest(messages)}
            self.replay.append((row, messages))
        self.baseline = {"records": [{k: v for k, v in row.items() if k != "mode"} for row, _ in self.replay],
                         "system_sha256": sha256(b"old system").hexdigest(),
                         "model": kimi.MODEL["model"], "parameters": kimi.MODEL["parameters"]}
        self.archive = {"manifest_sha256": kimi.digest(self.baseline), "records": [dict(row) for row, _ in self.replay]}
        kimi.save(kimi.OUT / "responses.json", self.archive)

    def test_only_system_content_changes_and_hashes_match_the_pair(self):
        manifest, requests = kimi._revision_three(self.baseline, self.replay)
        self.assertEqual(manifest["baseline_manifest_sha256"], kimi.digest(self.baseline))
        for field in ("model", "parameters"):
            self.assertEqual(self.baseline[field], manifest[field])
        for old, new, frozen in zip(self.replay, requests, manifest["records"], strict=True):
            meta, messages = new
            self.assertEqual(messages, [{"role": "system", "content": "new system"}, *old[1][1:]])
            self.assertEqual(meta, {**frozen, "mode": kimi.MODEL["name"]})
            self.assertEqual(meta["baseline_messages_sha256"], kimi.digest(old[1]))
            self.assertEqual(meta["messages_tail_sha256"], kimi.digest(old[1][1:]))
            self.assertEqual(meta["messages_sha256"], kimi.digest(messages))
        self.assertEqual(kimi._revision_three(self.baseline, self.replay), (manifest, requests))
        kimi.PROMPT3.write_text("```text\ndifferent revision\n```", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "frozen manifest"):
            kimi._revision_three(self.baseline, self.replay)

    def test_archive_payload_drift_blocks_freeze(self):
        self.archive["records"][0]["messages_sha256"] = "changed"
        kimi.save(kimi.OUT / "responses.json", self.archive)
        with self.assertRaisesRegex(ValueError, "observation 1"):
            kimi._revision_three(self.baseline, self.replay)
        self.assertFalse((kimi.OUT3 / "manifest.json").exists())
