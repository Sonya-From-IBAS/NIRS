import json
import sys
import tempfile
import unittest
from contextlib import nullcontext, redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import run_mysql_llm_300 as prefix
import run_mysql_llm_validation as runner
from run_mysql_llm_pilot import digest


class ModelPrefixTest(unittest.TestCase):
    def test_truncation_is_counted_once_and_next_sql_is_processed(self):
        for name in ("glm53", "qwen38"):
            with self.subTest(model=name):
                self.check_missing_label_and_cached_replay(prefix.CANDIDATES[name], {"finish_reason": "length"},
                                                          "finish=length", continue_on_length=True)

    def test_qwen_empty_final_content_is_counted_once_and_next_sql_is_processed(self):
        for content in (None, ""):
            with self.subTest(content=content):
                self.check_missing_label_and_cached_replay(
                    prefix.CANDIDATES["qwen38"], {"finish_reason": "stop", "content": content},
                    "empty final content", continue_on_empty=True,
                )

    def check_missing_label_and_cached_replay(self, model, missing, reason, **flags):
        replies = [
            {"actual_model": model["model"], "status": "invalid_response", **missing},
            {"actual_model": model["model"], "status": "ok", "label": "legit", "reason": "Aggregate."},
        ]
        requests = []
        for i in (1, 2):
            messages = [{"role": "user", "content": f"SELECT {i}"}]
            meta = {"id": i, "mode": model["name"], "messages_sha256": digest(messages)}
            requests.append((meta, messages))
        with tempfile.TemporaryDirectory() as name, \
                patch.object(runner, "create_client", return_value=nullcontext(None)), \
                patch("run_mysql_llm_pilot.classify_once", side_effect=replies) as api:
            for new_calls in (2, 0):
                with redirect_stdout(StringIO()) as output:
                    self.assertEqual(runner.dispatch(requests, 4, Path(name), model=model, **flags), new_calls)
                self.assertIn(f"NO LABEL ID 1, {reason}", output.getvalue())
                self.assertIn("PORTION DONE 1-2, valid 1/2", output.getvalue())
            self.assertEqual(api.call_count, 2)

    def test_continue_on_length_preserves_other_stop_conditions(self):
        cases = ({"actual_model": "different"}, {"finish_reason": "stop"},
                 {"status": "api_error", "http_status": 429})
        for name in ("glm53", "qwen38"):
            model = prefix.CANDIDATES[name]
            base = {"actual_model": model["model"], "status": "invalid_response", "finish_reason": "length"}
            for updates in cases:
                with self.subTest(model=name, updates=updates), \
                        patch.object(runner, "create_client", return_value=nullcontext(None)), \
                        patch.object(runner, "attempt", return_value=(base | updates, True)) as api, \
                        redirect_stdout(StringIO()):
                    with self.assertRaisesRegex(RuntimeError, "ID 1"):
                        runner.dispatch([({"id": 1}, []), ({"id": 2}, [])], 4, model=model, continue_on_length=True)
                    self.assertEqual(api.call_count, 1)

    def test_continue_on_empty_requires_an_explicit_empty_completed_qwen_reply(self):
        model = prefix.CANDIDATES["qwen38"]
        base = {"actual_model": model["model"], "status": "invalid_response", "finish_reason": "stop"}
        cases = ({}, {"content": "{bad"}, {"content": " "}, {"content": "", "finish_reason": "length"},
                 {"content": "", "actual_model": "different"}, {"content": "", "status": "api_error"})
        for updates in cases:
            with self.subTest(updates=updates), \
                    patch.object(runner, "create_client", return_value=nullcontext(None)), \
                    patch.object(runner, "attempt", return_value=(base | updates, True)) as api, \
                    redirect_stdout(StringIO()):
                with self.assertRaisesRegex(RuntimeError, "ID 1"):
                    runner.dispatch([({"id": 1}, []), ({"id": 2}, [])], 4, model=model, continue_on_empty=True)
                self.assertEqual(api.call_count, 1)
        with patch.object(runner, "create_client") as client, self.assertRaisesRegex(ValueError, "only for Qwen"):
            runner.dispatch([], 4, model=prefix.CANDIDATES["glm53"], continue_on_empty=True)
        client.assert_not_called()

    def test_checkpoint_is_opt_in_and_only_applied_to_its_mode(self):
        def fake_prepare(model, mode, selection, out):
            return {"prompt_mode": mode}, []

        with patch.object(prefix, "prepare", side_effect=fake_prepare), \
                patch.object(prefix, "confirmed_prefix", return_value=(5, 4)) as verify, \
                patch.object(prefix, "run_validation") as run, redirect_stdout(StringIO()):
            argv = ["run", "--model", "glm53", "--send"]
            with patch.object(sys, "argv", argv):
                prefix.main()
            self.assertEqual([call.kwargs["checkpoint"] for call in run.call_args_list], [None, None])
            verify.assert_not_called()
            run.reset_mock()
            with patch.object(sys, "argv", argv + ["--resume-zero-checkpoint", "stop.json"]):
                prefix.main()
            self.assertEqual([call.kwargs["checkpoint"] for call in run.call_args_list], [Path("stop.json"), None])
            self.assertEqual(verify.call_args.args[0]["prompt_mode"], "zero_shot")
            run.reset_mock()
            verify.side_effect = ValueError("does not match")
            with patch.object(sys, "argv", argv + ["--resume-few-checkpoint", "wrong.json"]), \
                    self.assertRaisesRegex(ValueError, "does not match"):
                prefix.main()
            run.assert_not_called()

    def test_run_uses_requested_model_and_keeps_separate_receipts_for_each_mode(self):
        model = prefix.CANDIDATES["glm53"]
        messages = [{"role": "user", "content": "SELECT 1"}]
        member = dict(id=1, sql_sha256="sql", group_id="grp", expected="legit",
                      messages_sha256=digest(messages))
        meta = {**member, "mode": model["name"]}
        manifest = {k: model[k] for k in ("model", "provider", "parameters")}
        manifest.update(attempt_cap=1, records=[member], max_concurrency=4, sdk_retries=0)
        reply = dict(status="ok", actual_model=model["model"], label="legit")
        with tempfile.TemporaryDirectory() as name, redirect_stdout(StringIO()), \
                patch.object(runner, "create_client", return_value=nullcontext("client")) as clients, \
                patch("run_mysql_llm_pilot.classify_once", return_value=reply) as service:
            root = Path(name)
            for mode in ("zero_shot", "few_shot", "few_shot"):
                manifest["prompt_mode"] = mode
                path = root / "out" / mode
                runner.run_validation(manifest, [(meta, messages)], model=model, expected_rows=1,
                                      local=root / mode, out=path, lock_dir=root)
                archive = json.loads((path / "responses.json").read_text(encoding="utf-8"))
                self.assertEqual(archive["records"], [{**meta, **reply}])
                self.assertTrue((root / mode / "01-glm53.reserved").is_file())
            self.assertTrue(all(call.args == (model,) for call in clients.call_args_list))
            self.assertEqual(service.call_count, 2)
            service.assert_called_with("client", messages, model)

    def test_rejects_reordered_prefix_before_dispatch(self):
        selection = json.loads(prefix.SELECTION.read_text(encoding="utf-8"))
        manifest = json.loads((prefix.KIMI_500 / "manifest.json").read_text(encoding="utf-8"))
        selection["sql_sha256"][:2] = reversed(selection["sql_sha256"][:2])
        with self.assertRaisesRegex(ValueError, "original validation prefix"):
            prefix.prefix_inputs(manifest, [], selection, prefix.CANDIDATES["glm53"])
