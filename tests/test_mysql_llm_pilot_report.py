from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from report_mysql_llm_pilot import CLASSES, MODES, render, summarize


class PairedPilotReportTest(unittest.TestCase):
    def setUp(self):
        self.rows = []
        for mode in MODES:
            for i, label in enumerate(CLASSES, 1):
                self.rows.append({"id": i, "mode": mode, "sql_sha256": str(i),
                                  "expected": label, "status": "ok", "label": label,
                                  "reason": "Основание", "elapsed_s": 1.0,
                                  "usage": {"total_tokens": 10}})

    def test_api_error_is_a_false_negative_and_pairing_uses_id(self):
        self.rows[0].update(status="api_error", label=None, usage=None)
        self.rows[-1].update(label="privilege")
        self.rows.reverse()
        scores = summarize(self.rows, 4)
        zero = scores["by_mode"]["zero_shot"]
        self.assertEqual(zero["correct"], 4)
        self.assertEqual(zero["macro_f1"], .8)
        self.assertEqual(zero["confusion_matrix"]["legit"]["no_answer"], 1)
        self.assertEqual(zero["tokens"]["total_tokens"], 40)
        self.assertEqual(zero["tokens"]["total_tokens_calls"], 4)
        self.assertEqual(scores["paired"]["fixed_ids"], [1])
        self.assertEqual(scores["paired"]["regressed_ids"], [5])
        self.assertEqual(scores["paired"]["mcnemar_exact_p"], 1.0)
        self.assertIn("api_error", render(scores, self.rows))

    def test_unmatched_inputs_fail(self):
        self.rows[-1]["sql_sha256"] = "different"
        with self.assertRaisesRegex(ValueError, "different SQL"):
            summarize(self.rows, 0)
        with self.assertRaisesRegex(ValueError, "one recorded outcome"):
            summarize(self.rows[:-1], 0)
