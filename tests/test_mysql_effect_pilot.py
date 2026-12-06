import csv
import json
import sys
import unittest
if __package__:
    from .archived_release import historical_snapshot
else:
    from archived_release import historical_snapshot
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import mysql_effect_pilot as pilot


class EffectPilotTests(unittest.TestCase):
    @historical_snapshot("pilot")
    def test_features_do_not_depend_on_pair_side_or_reference(self):
        catalog = pilot.load_json(pilot.DATA / "contracts.json")
        reference = pilot.load_json(pilot.DATA / "reference.json")
        legacy = pilot.admitted_pairs()
        facts = pilot.load_facts(legacy, catalog)
        rows = pilot.new_examples(catalog, reference)
        pairs = defaultdict(list)
        for r in rows:
            pairs[r["pair"]].append(r)
        for a, b in pairs.values():
            self.assertNotEqual(a["target"], b["target"])
            self.assertEqual(*pilot.operation_features([a, b], facts))
        self.assertEqual(len(pairs), 108)
        for app, routes in reference.items():
            for route, label in routes.items():
                routes[route] = "privilege" if label == "exfiltration" else "exfiltration"
        changed = pilot.new_examples(catalog, reference)
        self.assertEqual([r["input"] for r in rows], [r["input"] for r in changed])
        self.assertEqual(sum(a["target"] != b["target"] for a, b in zip(rows, changed)), 108)

    def test_archived_control_and_feature_only_gate(self):
        def read(path):
            with path.open(encoding="utf-8-sig", newline="") as f:
                return list(csv.DictReader(f))

        previous = {(r["model"], r["id"]): r for r in read(pilot.PREVIOUS / "predictions.csv")
                    if r["application"] == "case_review" and r["mode"] == "context"}
        results = read(pilot.OUT / "predictions.csv")
        gates = defaultdict(list)
        reproduced = set()
        for r in results:
            gates[r["cohort"], r["training"], r["model"], r["id"]].append(r["gate"])
            if (r["cohort"], r["training"], r["mode"]) == ("case_review", "original", "context"):
                key = r["model"], r["id"]
                self.assertEqual(tuple(r[k] for k in ("prediction", "type_if_flagged", "gate", "truth")),
                                 tuple(previous[key][k] for k in ("prediction", "type_if_flagged", "gate", "truth")))
                reproduced.add(key)
        self.assertEqual(reproduced, previous.keys())
        self.assertEqual(len(gates), (72 + 160) * 2 * 3)
        self.assertTrue(all(len(v) == 3 and len(set(v)) == 1 for v in gates.values()))

    @historical_snapshot("effect")
    def test_separate_artifacts_and_checksums(self):
        manifest = pilot.load_json(pilot.OUT / "run.json")
        for name, sha in manifest["sha256"].items():
            self.assertEqual(pilot.digest(pilot.BATCH.parent / name), sha)
        for role, n in [("development_fit", 144), ("unseen_development_app", 72)]:
            rows = [json.loads(line) for line in (pilot.DATA / (role + ".jsonl")).read_bytes().splitlines()]
            self.assertEqual(len(rows), n)
            self.assertEqual({r["role"] for r in rows}, {role})
            self.assertTrue(all((r["group"] == pilot.FRESH) == (role == "unseen_development_app") for r in rows))


if __name__ == "__main__":
    unittest.main()
