import copy
import sys
import unittest
if __package__:
    from .archived_release import historical_snapshot
else:
    from archived_release import historical_snapshot
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from prepare_mysql_first_batch import OUT, accepted_training_rows, audit_pair, load_json, make_new


class FirstBatchTests(unittest.TestCase):
    @historical_snapshot("pilot")
    def test_training_view_contains_complete_groups_and_excludes_style_controls(self):
        rows = list(accepted_training_rows())
        self.assertEqual(len({r["id"] for r in rows}), 152)
        self.assertEqual(Counter(r["target"] for r in rows), {"legit": 76, "privilege": 40, "exfiltration": 36})
        for group in {r["group"] for r in rows}:
            self.assertEqual({r["target"] for r in rows if r["group"] == group},
                             {"legit", "privilege", "exfiltration"})

    @historical_snapshot("pilot")
    def test_sql_action_does_not_uniquely_determine_attack_class(self):
        rows = list(accepted_training_rows())
        for keyword in ("SELECT", "INSERT"):
            self.assertEqual({r["target"] for r in rows if r["input"]["sql"].startswith(keyword + " ")},
                             {"legit", "privilege", "exfiltration"})

    def test_pair_rejects_changed_label_bound_type_or_policy(self):
        contracts = load_json(OUT / "contracts.json")
        rows, passports, specs = make_new(contracts)
        rows = rows[:2]
        v = rows[0]["input"]
        op = specs[v["operation"]]
        args = (passports[v["operation"]], op["family"], op["axis"], op["policy"],
                contracts["applications"][v["application"]]["actor_role"])
        audit_pair(rows, *args)
        for field in ("label", "type", "policy", "sql"):
            bad = copy.deepcopy(rows)
            if field == "label":
                bad[0]["reference"]["supported_class"] = "privilege"
            elif field == "type":
                bad[0]["input"]["values"][0] = str(bad[0]["input"]["values"][0])
            elif field == "policy":
                bad[0]["input"]["policy"][op["policy"]] = []
            else:
                bad[0]["input"]["sql"] += " ORDER BY 1"
            with self.subTest(field=field), self.assertRaises(ValueError):
                audit_pair(bad, *args)
