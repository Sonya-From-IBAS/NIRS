import os
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from report_mysql_llm_300 import CANDIDATES, compare_predictions, digest, partial_status, save, session_timing, verify_receipt


class Model300ReportTest(unittest.TestCase):
    def test_paired_comparisons_align_ids_and_include_missing_labels(self):
        inputs = [dict(id=i, sql_sha256=str(i), messages_sha256=str(i), expected="legit", group_id="g")
                  for i in range(1, 6)]
        candidate = [dict(row, label=label, status="invalid_response" if label is None else "ok")
                     for row, label in zip(inputs[:4], ("legit", "legit", None, "obfuscated"))]
        kimi = [dict(row, label=label, status="invalid_response" if label is None else "ok",
                     finish_reason="length" if label is None else "stop")
                for row, label in zip(inputs, ("legit", None, "legit", "sqli", None))]
        svc = [dict(row, linear_svc=label) for row, label in zip(inputs[:4], ("sqli", "sqli", "legit", "legit"))]
        counts, length = compare_predictions(candidate, kimi[::-1], svc[::-1])
        self.assertEqual(length, 1)
        self.assertEqual(counts["kimi"], dict(both_correct=1, model_only=1, reference_only=1, both_wrong=1))
        self.assertEqual(counts["linear_svc"], dict(both_correct=0, model_only=2, reference_only=2, both_wrong=0))
        kimi[0]["messages_sha256"] = "another-prompt"
        with self.assertRaisesRegex(ValueError, "messages_sha256"):
            compare_predictions(candidate, kimi, svc)

    def test_completed_and_interrupted_sessions_exclude_operator_pauses(self):
        model = CANDIDATES["glm53"]
        epoch = 1735689600  # 2025-01-01 00:00:00 UTC
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            save(folder / "start.json", {"started_utc": "2025-01-01T00:00:00+00:00"})
            times = [(0, 15), (1, 10), (100, 115), (101, 130)]
            for i, (began, ended) in enumerate(times, 1):
                for suffix, stamp in (("reserved", began), ("json", ended)):
                    p = folder / f"{i:02d}-glm53.{suffix}"
                    p.touch()
                    os.utime(p, (epoch + stamp, epoch + stamp))
            save(folder / "stopped_at_001.json", {"attempted": 2, "manifest_sha256": "hash"})
            partial = session_timing(folder, folder, model, "hash", 4)
            self.assertEqual(partial, {"wall_s": 130, "active_s": 45, "session_intervals_s": [15, 30]})
            save(folder / "stopped_at_004.json", {"attempted": 4, "manifest_sha256": "hash"})
            finished = session_timing(folder, folder, model, "hash", 5,
                                      {"wall_s": 204, "resumed_after": 4, "previous_interval_s": 130, "current_session_s": 4})
        self.assertEqual(finished, {"wall_s": 204, "active_s": 49, "session_intervals_s": [15, 30, 4]})

    def test_partial_status_distinguishes_failure_unknown_and_unreserved(self):
        model = CANDIDATES["glm53"]
        rows = [dict(id=i, messages_sha256=str(i), expected="legit") for i in range(1, 4)]
        manifest = {"records": rows, "parameters": model["parameters"]}
        with TemporaryDirectory() as temp:
            path = Path(temp)
            save(path / "start.json", {"manifest_sha256": digest(manifest)})
            for i in (1, 2):
                (path / f"{i:02d}-glm53.reserved").write_text(str(i), encoding="ascii")
            save(path / "01-glm53.json", dict(rows[0], mode="glm53", status="invalid_response",
                                              finish_reason="stop", content="invalid JSON",
                                              usage={"total_tokens": 123}, elapsed_s=1))
            result = partial_status(path, manifest, model)
        self.assertEqual((result["reserved"], result["receipts"], result["valid"]), (2, 1, 0))
        self.assertEqual(result["unknown_outcome_ids"], [2])
        self.assertEqual(result["first_unreserved_id"], 3)
        self.assertEqual(result["errors"][0]["format_issue"], "invalid_json")
        self.assertNotIn("content", result["errors"][0])
        self.assertEqual(result["known_total_tokens"], 123)

    def test_wrong_model_does_not_count_as_a_valid_response(self):
        member = {"id": 1, "messages_sha256": "hash", "expected": "legit"}
        row = dict(member, status="ok", label="legit", mode="glm53", actual_model=CANDIDATES["gptoss120"]["model"])
        with self.assertRaisesRegex(ValueError, "receipt"):
            verify_receipt(row, member, CANDIDATES["glm53"])
