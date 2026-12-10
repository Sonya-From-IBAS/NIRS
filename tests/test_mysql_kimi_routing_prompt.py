from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from run_mysql_kimi_routing_prompt import MODEL, VARIANTS, published_decision, waves
from smoke_mysql_llm_v3 import classify_once


class RoutingPromptTests(unittest.TestCase):
    def test_paired_schedule_balances_prompt_order(self):
        order = {index: [] for index in range(25)}
        for wave in waves(len(order)):
            self.assertLessEqual(len(wave), 4)
            for index, variant in wave:
                order[index].append(variant)
        for index, variants in order.items():
            self.assertEqual(variants, list(VARIANTS if index % 2 == 0 else VARIANTS[::-1]))

    def test_fallback_keeps_ml_without_presenting_it_as_kimi(self):
        receipt = {"candidates": ["legit", "obfuscated"], "status": "ok", "actual_model": MODEL["model"],
                   "label": "exfiltration", "reason": "Основание по SQL."}
        ok = published_decision(receipt, "with_candidates")
        # A third class is allowed even though neither ML candidate mentioned it.
        self.assertEqual((ok["final_label"], ok["label_source"]), ("exfiltration", "kimi"))
        for status in ("invalid_response", "api_error"):
            failed = published_decision(dict(receipt, status=status), "with_candidates")
            self.assertEqual((failed["final_label"], failed["label_source"]), ("legit", "ml_fallback"))
            self.assertNotIn("label", failed)
            self.assertFalse(failed["reason_present"])
        with self.assertRaises(ValueError):
            published_decision(dict(receipt, actual_model="different"), "sql_only")

    def test_api_format_and_fallback_for_unusable_answers(self):
        examples = (
            ('{"label":"obfuscated","reason":"Пояснение по запросу."}', "stop", "obfuscated", "kimi"),
            ('{"label":"obfuscated","reason":""}', "stop", "legit", "ml_fallback"),
            ('{"label":"unknown","reason":"Пояснение."}', "stop", "legit", "ml_fallback"),
            ('{"label":"obfuscated","reason":"Пояснение.","extra":0}', "stop", "legit", "ml_fallback"),
            ('{"label":"legit","label":"obfuscated","reason":"Пояснение."}', "stop", "legit", "ml_fallback"),
            (None, "length", "legit", "ml_fallback"),
        )
        for content, finish, label, source in examples:
            with self.subTest(content=content, finish=finish):
                reply = SimpleNamespace(model=MODEL["model"], usage=None, choices=[
                    SimpleNamespace(finish_reason=finish, message=SimpleNamespace(content=content))])
                client = SimpleNamespace(chat=SimpleNamespace(
                    completions=SimpleNamespace(create=lambda **_: reply)))
                receipt = classify_once(client, [], MODEL)
                decision = published_decision(dict(receipt, candidates=["legit", "sqli"]), "with_candidates")
                self.assertEqual((decision["final_label"], decision["label_source"]), (label, source))
