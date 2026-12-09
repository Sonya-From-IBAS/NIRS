from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from report_mysql_llm_prefix import COUNT, DEST, FEW, OUT, ZERO, build_summary, local_labels, read


class ValidationPrefixTest(unittest.TestCase):
    def test_incomplete_response_is_included_in_first_300(self):
        summary = build_summary()
        zero = summary["kimi_runs"][ZERO]
        self.assertEqual((zero["attempts"], zero["valid"], zero["missing_label_ids"]), (COUNT, COUNT - 1, [95]))
        for mode, folder in ((ZERO, OUT / ZERO), (FEW, OUT)):
            expected = sum(r["usage"]["total_tokens"] for r in read(folder / "responses.json")["records"]
                           if 1 <= r["id"] <= COUNT)
            self.assertEqual(summary["kimi_runs"][mode]["tokens"]["total_tokens"], expected)

    def test_detects_prediction_order_or_population_change(self):
        local, timing = read(DEST / "local_predictions.json"), read(DEST / "local_timing.json")
        reference = read(OUT / "manifest.json")["records"][:COUNT]
        local["records"][0], local["records"][1] = local["records"][1], local["records"][0]
        with self.assertRaisesRegex(ValueError, "observation"):
            local_labels(local, timing, reference, local["release"])
        local["records"][0], local["records"][1] = local["records"][1], local["records"][0]
        timing["rows"] = 500
        with self.assertRaisesRegex(ValueError, "timings"):
            local_labels(local, timing, reference, local["release"])
