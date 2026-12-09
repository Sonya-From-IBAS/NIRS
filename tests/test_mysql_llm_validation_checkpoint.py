import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from checkpoint_mysql_llm_validation import checkpoint, read
from run_mysql_llm_validation import MODEL, confirmed_prefix, digest


class CheckpointTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.local, self.out = Path(tmp.name) / "local", Path(tmp.name) / "results"

    @staticmethod
    def write(path, data):
        path.write_text(json.dumps(data), encoding="utf-8")

    def setup_mode(self, mode, http_error=False):
        local, out = (self.local, self.out) if mode == "few_shot" else (self.local / mode, self.out / mode)
        local.mkdir(parents=True, exist_ok=True)
        out.mkdir(parents=True, exist_ok=True)
        members = [dict(id=i, messages_sha256=f"{mode}{i}", expected="legit",
                        sql_sha256=f"sql{i}", group_id="grp") for i in range(1, 5)]
        manifest = dict(prompt_mode=mode, parameters={"max_tokens": 4096}, records=members,
                        classes=["other", "legit"], model=MODEL["model"])
        self.write(out / "manifest.json", manifest)
        self.write(local / "start.json", {"manifest_sha256": digest(manifest)})
        for member in members[:3]:
            i = member["id"]
            stem = f"{i:02d}-{MODEL['name']}"
            row = dict(member, mode=MODEL["name"], elapsed_s=1, usage={"total_tokens": 9}, status="ok",
                       label="legit" if i == 1 else "other", actual_model=MODEL["model"].removeprefix("hf:"),
                       finish_reason="stop", content="LOCAL", reason="LOCAL")
            if i == 2:
                del row["label"]
                if http_error:
                    for k in ("actual_model", "usage", "content", "finish_reason"):
                        del row[k]
                    row.update(status="api_error", error_type="RateLimitError", http_status=429)
                else:
                    row.update(status="invalid_response", content=None, finish_reason="length")
            (local / (stem + ".reserved")).write_text(member["messages_sha256"], encoding="ascii")
            self.write(local / (stem + ".json"), row)
        return manifest, local, out

    def test_both_modes_cover_in_flight_receipts_and_use_only_original_responses(self):
        for mode, http_error in (("few_shot", True), ("zero_shot", False)):
            with self.subTest(mode=mode):
                manifest, local, out = self.setup_mode(mode, http_error)
                self.write(local / "diagnostic_002_8192.json", {"id": 2, "label": "legit", "status": "ok"})
                path = checkpoint(mode, 2, self.local, self.out)
                self.assertEqual(path, out / "stopped_at_002.json")
                self.assertEqual(confirmed_prefix(manifest, path, local), (3, 2))
                snapshot = read(path)
                self.assertEqual(snapshot["mode"], mode)
                self.assertEqual(snapshot["attempted"], 3)
                self.assertEqual(snapshot["few_shot_attempted"], 3)
                self.assertEqual(snapshot["stopped_on"]["id"], 2)
                self.assertEqual(snapshot["next_unsent_id"], 4)
                self.assertEqual(snapshot["correct"], 1)
                self.assertEqual(snapshot["total_tokens"], None if http_error else 27)
                self.assertNotIn("LOCAL", path.read_text(encoding="utf-8"))
                self.assertNotIn("label", snapshot["records"][1])
                self.assertEqual(snapshot["statuses"], {"ok": 2, "api_error" if http_error else "invalid_response": 1})
                self.assertEqual(checkpoint(mode, 2, self.local, self.out), path)

    def test_rejects_missing_or_mismatched_evidence_without_publication(self):
        _, local, out = self.setup_mode("zero_shot")
        for name in ("02-kimi31pro.reserved", "02-kimi31pro.json", "03-kimi31pro.json"):
            path = local / name
            data = path.read_bytes()
            path.unlink()
            with self.subTest(missing=name), self.assertRaisesRegex(ValueError, "pair"):
                checkpoint("zero_shot", 2, self.local, self.out)
            path.write_bytes(data)
        with self.assertRaisesRegex(ValueError, "valid receipt"):
            checkpoint("zero_shot", 3, self.local, self.out)
        (local / "02-kimi31pro.reserved").write_text("different", encoding="ascii")
        with self.assertRaisesRegex(ValueError, "pair"):
            checkpoint("zero_shot", 2, self.local, self.out)
        self.assertFalse(list(out.glob("stopped_at_*")))

    def test_rejects_gaps_and_manifest_drift(self):
        manifest, local, out = self.setup_mode("few_shot")
        (local / "01-kimi31pro.json").unlink()
        (local / "01-kimi31pro.reserved").unlink()
        with self.assertRaisesRegex(ValueError, "contiguous"):
            checkpoint("few_shot", 2, self.local, self.out)
        self.write(out / "manifest.json", dict(manifest, revision="changed"))
        with self.assertRaisesRegex(ValueError, "manifest"):
            checkpoint("few_shot", 2, self.local, self.out)

    def test_old_checkpoint_survives_conflicting_receipts(self):
        _, local, _ = self.setup_mode("zero_shot")
        path = checkpoint("zero_shot", 2, self.local, self.out)
        original = path.read_bytes()
        source = local / "03-kimi31pro.json"
        self.write(source, dict(read(source), label="legit"))
        with self.assertRaisesRegex(ValueError, "Existing checkpoint differs"):
            checkpoint("zero_shot", 2, self.local, self.out)
        self.assertEqual(path.read_bytes(), original)
