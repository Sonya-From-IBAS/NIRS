import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from report_mysql_glm_retries import FOLDER, LIMIT, ORIGINAL, digest, read, rescore, zero_shot_label_table


class GlmRetryReportTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        source = ORIGINAL / "zero_shot"
        cls.manifest = read(source / "manifest.json")
        cls.original = read(source / "responses.json")
        cls.fixture = []
        for r in cls.original["records"]:
            if r["status"] != "ok":
                cls.fixture.append(dict(r, status="ok", label=r["expected"], reason="test",
                                        actual_model=cls.manifest["model"], finish_reason="stop",
                                        usage={"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
                                        original_manifest_sha256=digest(cls.manifest), timeout_s=420,
                                        parameters={**cls.manifest["parameters"], "max_tokens": LIMIT},
                                        **{k: cls.manifest[k] for k in ("model", "provider", "prompt_mode", "revision")}))

    def test_denominator_excludes_extra_attempts_but_cost_includes_them(self):
        result = rescore(self.manifest, self.original, self.fixture)
        self.assertEqual(result["after"]["correct"], result["before"]["correct"] + len(self.fixture))
        self.assertEqual(result["all_calls"], 314)
        self.assertEqual(result["all_usage"]["total_tokens"], result["original_usage"]["total_tokens"] + 28)
        self.assertEqual(result["after"]["valid"], 300)
        self.assertEqual(result["after"]["coverage"], 1)

    def test_wrong_mode_or_incomplete_retries_fail_validation(self):
        for records in (self.fixture[:-1], [dict(self.fixture[0], prompt_mode="few_shot"), *self.fixture[1:]]):
            with self.assertRaises(ValueError):
                rescore(self.manifest, self.original, records)

    def test_reference_fill_preserves_model_decisions(self):
        retries = read(FOLDER / "zero_shot/responses.json")["records"]
        rows = zero_shot_label_table(self.manifest, self.original["records"], retries)
        filled = [r for r in rows if r["label_source"] == "reference"]
        self.assertEqual([(r["id"], r["glm_label"], r["final_label"]) for r in filled],
                         [(208, None, "legit"), (221, None, "exfiltration")])
        self.assertEqual(len(rows), 300)
        self.assertTrue(all(r["glm_label"] == r["final_label"] for r in rows if r["label_source"] != "reference"))
