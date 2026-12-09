import csv
import gzip
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from report_mysql_llm_validation import (KIMI, KIMI_MODEL, NAMES, RESULTS, SUBSET_DIR, align, digest,
                                         publish, read, reported_charges, token_details)


class ValidationReportTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        subset = cls.subset = read(SUBSET_DIR / "validation_500.json")
        with gzip.open(RESULTS / "mysql_ml_v3/predictions.csv.gz", "rt", encoding="utf-8", newline="") as stream:
            local = {r["sql_sha256"]: r for r in csv.DictReader(stream) if r["split"] == "validation"}
        members = []
        for i, key in enumerate(subset["sql_sha256"], 1):
            item = local[key]
            members.append(dict(id=i, sql_sha256=key, messages_sha256=digest(i), expected=item["target_class"],
                                target_basis=item["target_basis"], group_id=item["group_id"]))
        cls.manifest = {"records": members, "model": KIMI_MODEL, "release": subset["release"], "split": "validation",
                        "prompt_mode": "few_shot", "revision": "revision_3", "provider": "fixture",
                        "subset_sql_sha256": subset["subset_sql_sha256"], "selection_manifest_sha256": digest(subset)}

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.folder = Path(self.tmp.name)
        self.rows = [dict(r, mode=KIMI, status="ok", label=r["expected"], elapsed_s=.5,
                          usage={"total_tokens": 2}) for r in reversed(self.manifest["records"])]
        self.archive = {"manifest_sha256": digest(self.manifest), "records": self.rows}
        self.benchmark = {"population_sha256": self.subset["subset_sql_sha256"], "release": self.subset["release"],
                          "split": "validation", "rows": 500, "passes": 3,
                          "methods": {m: {"calls": 1500, "mean_ms": 3., "median_ms": 2., "p95_ms": 7.}
                                      for m in NAMES if m != KIMI}}

    def run_report(self, mode="few_shot", **intervals):
        manifest = dict(self.manifest, prompt_mode=mode)
        archive = dict(self.archive, manifest_sha256=digest(manifest))
        dest = self.folder / "zero_shot" if mode == "zero_shot" else self.folder
        dest.mkdir(exist_ok=True)
        (self.folder / "local_timing.json").write_text(json.dumps(self.benchmark), encoding="utf-8")
        files = {"manifest.json": manifest, "responses.json": archive,
                 "timing.json": {"wall_s": 70., "manifest_sha256": archive["manifest_sha256"], **intervals}}
        for name, value in files.items():
            (dest / name).write_text(json.dumps(value), encoding="utf-8")
        return publish(self.folder, mode=mode)

    def test_zero_shot_report_keeps_wall_time_and_separate_active_intervals(self):
        self.run_report()
        few_readme = (self.folder / "README.md").read_text(encoding="utf-8")
        self.assertIn("пять размеченных примеров", few_readme)
        summary = self.run_report("zero_shot", previous_interval_s=10., current_session_s=50., resumed_after=95)
        run = summary["kimi_run"]
        self.assertEqual((run["wall_s"], run["active_s"], run["resumed_after"]), (70., 60., 95))
        dest = self.folder / "zero_shot"
        self.assertEqual(read(dest / "summary.json"), summary)
        self.assertTrue((dest / "confusion.png").read_bytes().startswith(b"\x89PNG"))
        zero_readme = (dest / "README.md").read_text(encoding="utf-8")
        self.assertIn("zero-shot", zero_readme)
        self.assertNotIn("пять размеченных примеров", zero_readme)
        self.assertIn("без ручной паузы", zero_readme)
        self.assertEqual((self.folder / "README.md").read_text(encoding="utf-8"), few_readme)

    def test_quality_failures_paired_timing_and_tokens_share_the_same_ids(self):
        a, b = [r for r in self.rows if r["expected"] == "legit"][:2]
        a.update(status="api_error", usage=None, elapsed_s=None, error_type="interrupted_unknown_outcome")
        b.update(label="sqli")
        c = next(r for r in self.rows if r["expected"] == "sqli")
        c.update(status="invalid_response", usage={"total_tokens": 4, "cost_usd": .08,
                                                  "prompt_tokens_details": {"cached_tokens": 0}})
        summary = self.run_report()
        score = summary["methods"][KIMI]
        self.assertEqual(score["correct"], 497)
        self.assertEqual(score["confusion_matrix"]["legit"]["no_answer"], 1)
        self.assertEqual(score["legit_false_positives"], 1)
        self.assertEqual(score["legit_fpr"], 1 / 250)
        self.assertEqual(score["per_class"]["sqli"]["fpr"], 1 / 437)
        self.assertAlmostEqual(score["weighted_f1"], (250 * 496 / 498 + 63 * 124 / 126 + 187) / 500)
        for m, pairs in summary["paired"].items():
            self.assertEqual(sum(pairs.values()), 500)
            self.assertEqual(pairs["kimi_only"] + pairs["both_correct"], score["correct"])
            self.assertEqual(pairs["local_only"] + pairs["both_correct"], summary["methods"][m]["correct"])
        run = summary["kimi_run"]
        self.assertEqual(run["tokens"]["total_tokens"], 1000)
        self.assertEqual(run["tokens"]["total_tokens_calls"], 499)
        self.assertIsNone(run["tokens"]["prompt_tokens"])
        self.assertEqual(run["reported_charges"], {"USD": {"amount": .08, "calls": 1}})
        self.assertEqual(run["token_details"], {"cached_tokens": {"tokens": 0, "calls": 1}})
        self.assertEqual(run["all_latency_s"]["count"], 499)
        self.assertEqual(run["failed_latency_s"]["count"], 1)
        self.assertEqual(run["latency_s"]["count"], 498)
        self.assertEqual(run["latency_s"]["p95"], .5)
        self.assertEqual(read(self.folder / "summary.json"), summary)
        self.assertIn("497/500", (self.folder / "README.md").read_text(encoding="utf-8"))
        self.assertTrue((self.folder / "confusion.png").read_bytes().startswith(b"\x89PNG"))

    def test_rejects_wrong_population_for_time_measurement(self):
        self.benchmark["population_sha256"] = self.subset["parent_sql_sha256"]
        with self.assertRaisesRegex(ValueError, "latency benchmark"):
            self.run_report()
        self.assertFalse((self.folder / "summary.json").exists())

    def test_rejects_wrong_prompt_or_incomplete_coverage(self):
        self.rows[0]["messages_sha256"] = digest("wrong prompt")
        with self.assertRaisesRegex(ValueError, "frozen observation"):
            align(self.subset, self.manifest, self.archive)
        self.rows.pop(0)
        with self.assertRaisesRegex(ValueError, "exactly one"):
            align(self.subset, self.manifest, self.archive)

    def test_currency_is_preserved_and_absence_is_distinct_from_zero(self):
        self.assertEqual(reported_charges([{"usage": {"total_tokens": 17}}]), {})
        self.assertEqual(reported_charges([{"usage": {"cost": 0.}}, {"billing": {"amount": 2., "currency": "EUR"}}]),
                         {"unspecified": {"amount": 0., "calls": 1}, "EUR": {"amount": 2., "calls": 1}})

    def test_counts_reasoning_once_per_call_in_nested_and_flat_receipts(self):
        usages = [{"reasoning_tokens": 8192},
                  {"reasoning_tokens": 4, "completion_tokens_details": {"reasoning_tokens": 4}},
                  {"reasoning_tokens": 8, "completion_tokens_details": {"reasoning_tokens": None}},
                  {"reasoning_tokens": 3, "completion_tokens_details": {"reasoning_tokens": 0}},
                  {"reasoning_tokens": 0}, {"reasoning_tokens": None}, None]
        self.assertEqual(token_details([{"usage": u} for u in usages]),
                         {"reasoning_tokens": {"tokens": 8204, "calls": 5}})
