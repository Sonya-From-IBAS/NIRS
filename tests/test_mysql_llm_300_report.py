import json
import os
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from sklearn.metrics import accuracy_score, f1_score, recall_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from report_mysql_llm_300 import (CANDIDATES, compare_predictions, digest, partial_status, response_profile,
                                 read, roots, save, session_timing, verify_receipt)


class Model300ReportTest(unittest.TestCase):
    def test_published_qwen_tables_only_fill_missing_labels(self):
        _, root = roots("qwen38")
        summary = read(root / "summary.json")
        for mode, fills, model_correct in (("zero_shot", 29, 245), ("few_shot", 30, 249)):
            with self.subTest(mode=mode):
                folder = root / mode
                members = read(folder / "manifest.json")["records"]
                receipts = read(folder / "responses.json")["records"]
                rows = [json.loads(line) for line in
                        (folder / "labels_with_reference.jsonl").read_text(encoding="utf-8").splitlines()]
                self.assertEqual([r["id"] for r in rows], list(range(1, 301)))
                for row, member, receipt in zip(rows, members, receipts, strict=True):
                    self.assertEqual((row["id"], row["sql_sha256"], row["reference_label"]),
                                     (member["id"], member["sql_sha256"], member["expected"]))
                    self.assertEqual((row["id"], row["sql_sha256"]), (receipt["id"], receipt["sql_sha256"]))
                    supplied = receipt["status"] == "ok"
                    self.assertEqual(row["label_source"], "qwen" if supplied else "reference")
                    self.assertEqual(row["qwen_label"], receipt["label"] if supplied else None)
                    self.assertEqual(row["final_label"], receipt["label"] if supplied else member["expected"])
                self.assertEqual(sum(r["label_source"] == "reference" for r in rows), fills)
                self.assertEqual(sum(r["qwen_label"] == r["reference_label"] for r in rows), model_correct)
                self.assertEqual(sum(r["final_label"] == r["reference_label"] for r in rows), model_correct + fills)
                expected = [r["reference_label"] for r in rows]
                classes = sorted(set(expected))
                for field, scores in (
                    ("qwen_label", summary["methods"][f"qwen38_{mode}"]),
                    ("final_label", summary["reference_completion"][mode]["metrics_after_fill"]),
                ):
                    predicted = [r[field] or "missing" for r in rows]
                    self.assertAlmostEqual(scores["accuracy"], accuracy_score(expected, predicted))
                    for average in ("macro", "weighted"):
                        self.assertAlmostEqual(scores[f"{average}_f1"], f1_score(
                            expected, predicted, labels=classes, average=average))
                    recall = recall_score(expected, predicted, labels=classes, average=None)
                    for label, value in zip(classes, recall, strict=True):
                        self.assertAlmostEqual(scores["per_class"][label]["recall"], value)

    def test_paired_comparisons_align_ids_and_include_missing_labels(self):
        inputs = [dict(id=i, sql_sha256=str(i), messages_sha256=str(i), expected="legit", group_id="g")
                  for i in range(1, 6)]
        candidate = [dict(row, label=label, status="invalid_response" if label is None else "ok")
                     for row, label in zip(inputs[:4], ("legit", "legit", None, "obfuscated"))]
        kimi = [dict(row, label=label, status="invalid_response" if label is None else "ok",
                     finish_reason="length" if label is None else "stop")
                for row, label in zip(inputs, ("legit", None, "legit", "sqli", None))]
        svc = [dict(row, linear_svc=label) for row, label in zip(inputs[:4], ("sqli", "sqli", "legit", "legit"))]
        for r, latency in zip(kimi, [2, 4, 6, 8, 999]):
            r["elapsed_s"] = latency
        kimi[0]["usage"] = {"reasoning_tokens": 0}
        kimi[2]["usage"] = {"completion_tokens_details": {"reasoning_tokens": 18}}
        counts, selected = compare_predictions(candidate, kimi[::-1], svc[::-1])
        profile = response_profile(selected, 4096)
        self.assertEqual((profile["calls"], profile["length_outcomes"], profile["length_rate"]), (4, 1, .25))
        self.assertEqual(profile["reasoning_tokens"], {"mean": 9, "calls": 2, "tokens": 18})
        self.assertEqual(profile["latency_s"]["mean"], 5)
        self.assertEqual(profile["latency_s"]["p50"], 5)
        self.assertAlmostEqual(profile["latency_s"]["p95"], 7.7)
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
