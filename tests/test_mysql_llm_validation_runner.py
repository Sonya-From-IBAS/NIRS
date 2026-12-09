import json
import sys
import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import run_mysql_llm_validation as runner


class ValidationRunnerTest(unittest.TestCase):
    def test_denied_first_call_prevents_sending_the_remaining_cohort(self):
        requests = [({"id": i}, []) for i in range(1, 21)]
        denied = {"id": 1, "status": "api_error", "http_status": 402}
        with patch.object(runner, "create_client", return_value=nullcontext(None)), \
                patch.object(runner, "attempt", return_value=(denied, True)) as api:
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
