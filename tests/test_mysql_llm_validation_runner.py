import json
import sys
import tempfile
import unittest
from contextlib import nullcontext, redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import run_mysql_llm_validation as runner


class ValidationRunnerTest(unittest.TestCase):
    def test_denied_first_call_prevents_sending_the_remaining_cohort(self):
        requests = [({"id": i}, []) for i in range(1, 21)]
        denied = {"id": 1, "status": "api_error", "http_status": 402}
        with patch.object(runner, "create_client", return_value=nullcontext(None)), \
                patch.object(runner, "attempt", return_value=(denied, True)) as api, redirect_stdout(StringIO()):
            with self.assertRaisesRegex(RuntimeError, "402"):
                runner.dispatch(requests, 4)
        api.assert_called_once()

    def test_missing_receipt_with_reservation_is_scored_separately_from_an_unsent_id(self):
        member = {"id": 1, "expected": "legit", "group_id": "test", "sql_sha256": "sql", "messages_sha256": "msg"}
        manifest = {"records": [member]}
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            with patch.object(runner, "LOCAL", folder), patch.object(runner, "OUT", folder):
                with self.assertRaisesRegex(ValueError, "reservation"):
                    runner.collect(manifest)
                (folder / "01-kimi31pro.reserved").write_text("msg", encoding="ascii")
                rows = runner.collect(manifest)
                self.assertEqual(rows[0]["error_type"], "interrupted_unknown_outcome")
                self.assertEqual(json.loads((folder / "responses.json").read_text(encoding="utf-8"))["records"], rows)

    def test_first_invalid_or_rate_limited_result_blocks_further_waves(self):
        requests = [({"id": i}, []) for i in range(1, 51)]
        for failure in ({"status": "invalid_response", "finish_reason": "length"},
                        {"status": "api_error", "http_status": 429}):
            def reply(client, req, folder, model):
                row = {"id": req[0]["id"], "actual_model": model["model"], "status": "ok"}
                if row["id"] == 2:
                    row.update(failure)
                return row, True
            with self.subTest(failure=failure), patch.object(runner, "create_client", return_value=nullcontext(None)), \
                    patch.object(runner, "attempt", side_effect=reply) as api, redirect_stdout(StringIO()) as output:
                with self.assertRaisesRegex(RuntimeError, "ID 2"):
                    runner.dispatch(requests, 4)
                self.assertEqual(sorted(call.args[1][0]["id"] for call in api.call_args_list), [1, 2, 3, 4, 5])
                self.assertNotIn("PORTION DONE", output.getvalue())

    def test_progress_marks_each_completed_portion(self):
        requests = [({"id": i}, []) for i in range(1, 28)]
        with patch.object(runner, "create_client", return_value=nullcontext(None)), \
                patch.object(runner, "attempt", return_value=({"status": "ok", "actual_model": runner.MODEL["model"]}, True)), \
                redirect_stdout(StringIO()) as output:
            self.assertEqual(runner.dispatch(requests, 4), 27)
        self.assertEqual(output.getvalue().splitlines(), [
            "PORTION START 1-25 of 27", "PORTION DONE 1-25, valid 25/27",
            "PORTION START 26-27 of 27", "PORTION DONE 26-27, valid 27/27",
        ])

    def test_resume_uses_only_the_unsent_ids_with_original_portion_boundaries(self):
        requests = [({"id": i}, []) for i in range(1, 53)]
        ok = {"status": "ok", "actual_model": runner.MODEL["model"]}
        with patch.object(runner, "create_client", return_value=nullcontext(None)), \
                patch.object(runner, "attempt", return_value=(ok, True)) as api, redirect_stdout(StringIO()) as output:
            self.assertEqual(runner.dispatch(requests, 4, resume_after=47, previous_valid=46), 5)
        self.assertEqual(sorted(call.args[1][0]["id"] for call in api.call_args_list), [48, 49, 50, 51, 52])
        self.assertEqual(output.getvalue().splitlines(), [
            "PORTION START 48-50 of 52", "PORTION DONE 26-50, valid 49/52",
            "PORTION START 51-52 of 52", "PORTION DONE 51-52, valid 51/52",
        ])
