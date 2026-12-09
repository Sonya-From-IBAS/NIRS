import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from report_mysql_llm_paired_validation import (FEW, METHOD_NAMES, MODES, OUT, SUBSET_DIR, ZERO, check_manifests,
                                              digest, publish, read)


class PairedValidationReportTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.paths = {FEW: self.folder, ZERO: self.folder / ZERO}
        self.paths[ZERO].mkdir()
        self.subset = read(SUBSET_DIR / "validation_500.json")
        self.manifests = {FEW: read(OUT / "manifest.json"), ZERO: read(OUT / ZERO / "manifest.json")}

    def save_receipts(self):
        local_time = read(OUT / "local_timing.json")
        (self.folder / "local_timing.json").write_text(json.dumps(local_time), encoding="utf-8")
        for mode, manifest in self.manifests.items():
            path = self.paths[mode]
            sha = digest(manifest)
            rows = [dict(r, mode="kimi31pro", status="ok", label=r["expected"], actual_model=manifest["model"],
                         usage={"total_tokens": 10 if mode == ZERO else 30}, elapsed_s=1 if mode == ZERO else 2)
                    for r in manifest["records"]]
            # Few-shot fixes ID 1, regresses on ID 2. ID 3 is wrong under both modes.
            rows[0 if mode == ZERO else 1].update(status="invalid_response")
            rows[2].update(status="api_error", usage=None, elapsed_s=None, actual_model=None)
            files = {"manifest.json": manifest, "responses.json": {"records": rows[::-1], "manifest_sha256": sha},
                     "timing.json": {"manifest_sha256": sha, "wall_s": 200 if mode == ZERO else 400}}
            for name, value in files.items():
                (path / name).write_text(json.dumps(value), encoding="utf-8")

    def test_paired_results_include_each_outcome_and_all_six_methods(self):
        self.save_receipts()
        summary = publish(self.folder)
        self.assertEqual(list(summary["methods"]), list(METHOD_NAMES))
        p = summary["paired"]
        self.assertEqual([p["both_correct"], p["zero_shot_only"], p["few_shot_only"], p["both_wrong"]],
                         [497, 1, 1, 1])
        self.assertEqual((p["fixed_ids"], p["regressed_ids"]), ([1], [2]))
        for mode in MODES:
            self.assertEqual(summary["methods"][mode]["correct"], 498)
            combined = summary["paired_with_local"][mode]
            for method, counts in combined.items():
                self.assertEqual(counts["both_correct"] + counts["local_only"], summary["methods"][method]["correct"])
                self.assertEqual(sum(counts.values()), 500)
            run = summary["kimi_runs"][mode]
            self.assertEqual(run["tokens"]["total_tokens"], 499 * (10 if mode == ZERO else 30))
            self.assertEqual(run["tokens"]["total_tokens_calls"], 499)
            self.assertEqual(run["all_latency_s"]["count"], 499)
            self.assertEqual(run["failed_latency_s"]["count"], 1)
            self.assertEqual(run["wall_s"], 200 if mode == ZERO else 400)
        dest = self.folder / "paired"
        self.assertEqual(summary, read(dest / "summary.json"))
        report = (dest / "README.md").read_text(encoding="utf-8")
        self.assertTrue(all(name in report for name in METHOD_NAMES.values()))
        self.assertTrue((dest / "confusion.png").read_bytes().startswith(b"\x89PNG"))
        self.assertFalse((self.folder / "summary.json").exists())

    def test_rejects_mismatched_metadata_or_same_messages(self):
        for field in ("provider", "parameters", "system_sha256", "demonstrations"):
            with self.subTest(field=field):
                manifests = copy.deepcopy(self.manifests)
                manifests[ZERO][field] = "changed"
                with self.assertRaisesRegex(ValueError, field):
                    check_manifests(self.subset, manifests)
        for field in ("expected", "group_id", "sql_sha256"):
            with self.subTest(field=field):
                manifests = copy.deepcopy(self.manifests)
                manifests[ZERO]["records"][0][field] = "changed"
                with self.assertRaisesRegex(ValueError, field):
                    check_manifests(self.subset, manifests)
        self.manifests[ZERO]["records"][0]["messages_sha256"] = self.manifests[FEW]["records"][0]["messages_sha256"]
        with self.assertRaisesRegex(ValueError, "distinct message"):
            check_manifests(self.subset, self.manifests)

    def test_incomplete_or_cross_mode_receipts_cannot_publish(self):
        self.save_receipts()
        file = self.paths[ZERO] / "responses.json"
        archive = read(file)
        archive["manifest_sha256"] = digest(self.manifests[FEW])
        file.write_text(json.dumps(archive), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "different request manifest"):
            publish(self.folder)
        archive["manifest_sha256"] = digest(self.manifests[ZERO])
        archive["records"].pop()
        file.write_text(json.dumps(archive), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "exactly one"):
            publish(self.folder)
        self.assertFalse((self.folder / "paired").exists())
