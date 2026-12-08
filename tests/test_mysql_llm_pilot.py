import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import run_mysql_llm_pilot as pilot
from run_mysql_llm_kimi import MODEL as KIMI
from mysql_llm_pilot_inputs import messages_for
from mysql_ml_data import TARGET_CLASSES


class PilotTest(unittest.TestCase):
    def test_selected_model_reaches_client_with_its_own_parameters(self):
        client = Mock()
        call = client.chat.completions.create
        response = call.return_value
        response.model = "moonshotai/Kimi-K3.1-Pro"
        response.usage = None
        choice = Mock(finish_reason="stop")
        choice.message.content = '{"label":"legit","reason":"Обычная выборка."}'
        response.choices = [choice]
        messages = [{"role": "user", "content": '{"sql":"SELECT 1"}'}]
        request = {"id": 1, "mode": KIMI["name"], "messages_sha256": pilot.digest(messages)}, messages
        with tempfile.TemporaryDirectory() as name:
            row, sent = pilot.attempt(client, request, Path(name), KIMI)
        call.assert_called_once_with(model=KIMI["model"], messages=messages, **KIMI["parameters"])
        self.assertTrue(sent)
        self.assertEqual((row["actual_model"], row["status"]), (response.model, "ok"))

    def test_only_demonstrations_differ(self):
        shots = [{"sql": "SELECT 1", "label": c, "reason": "demo"} for c in sorted(TARGET_CLASSES)]
        zero = messages_for("system", shots, "SELECT 2", "zero_shot")
        few = messages_for("system", shots, "SELECT 2", "few_shot")
        self.assertEqual(zero, [few[0], few[-1]])
        self.assertEqual([m["role"] for m in few[1:-1]], ["user", "assistant"] * 5)
        self.assertEqual(zero[-1]["content"], '{"sql": "SELECT 2"}')

    def test_completed_and_uncertain_attempts_are_never_repeated(self):
        meta = {"id": 1, "mode": "zero_shot", "messages_sha256": "abc"}
        request = meta, [{"role": "user", "content": "sample"}]
        with tempfile.TemporaryDirectory() as name, patch.object(pilot, "LOCAL", Path(name)), \
                patch.object(pilot, "classify_once", return_value={"status": "ok", "label": "legit"}) as api:
            result, sent = pilot.attempt(None, request)
            self.assertTrue(sent)
            self.assertEqual(pilot.attempt(None, request), (result, False))
            (Path(name) / "01-zero_shot.json").unlink()
            interrupted, sent = pilot.attempt(None, request)
            self.assertFalse(sent)
            self.assertEqual(interrupted["error_type"], "interrupted_unknown_outcome")
            api.assert_called_once()
