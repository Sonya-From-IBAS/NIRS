import unittest
if __package__:
    from .archived_release import historical_snapshot
else:
    from archived_release import historical_snapshot
from collections import Counter
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import prepare_mysql_verb_balance as batch


class BalanceTests(unittest.TestCase):
    @historical_snapshot("pilot")
    def test_old_observations_preserved_and_inputs_unique(self):
        old = {r["id"]: r for r in batch.accepted_training_rows()}
        new = list(batch.accepted_training_rows(batch.OUT))
        for r in new:
            if r["id"] in old:
                self.assertEqual((r["input"], r["target"]), (old[r["id"]]["input"], old[r["id"]]["target"]))
        self.assertTrue(old.keys() <= {r["id"] for r in new})
        self.assertEqual(Counter(r["target"] for r in new), {"legit": 144, "privilege": 72, "exfiltration": 72})
        self.assertEqual(len({r["group"] for r in new}), 5)

    @historical_snapshot("pilot")
    def test_balance_is_conditional_on_application_and_verb(self):
        new = list(batch.accepted_training_rows(batch.OUT))
        scores = batch.score(new)
        self.assertEqual(len(scores), 6)
        for app in scores.values():
            for cell in app["cells"].values():
                self.assertEqual(cell["privilege"], cell["exfiltration"])
        self.assertEqual(scores, batch.load_json(batch.OUT / "shortcut_audit.json")["after"])

    @historical_snapshot("batch02")
    def test_contracts_resolve_for_each_new_input(self):
        contracts = batch.load_json(batch.OUT / "operation_contracts.json")
        for r in batch.read_lines(batch.OUT / "observations.jsonl"):
            v = r["input"]
            p = contracts[v["operation"]]
            self.assertEqual((p["application"], p["template"], p["parameters"], p["version"]),
                             (v["application"], v["template"], v["parameter_contract"], v["operation_version"]))
            for request_field, policy_field in p["request_to_policy"].items():
                self.assertIn(request_field, v["request"])
                self.assertIn(policy_field, v["policy"])
