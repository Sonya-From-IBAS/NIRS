import sys
import unittest
if __package__:
    from .archived_release import historical_snapshot
else:
    from archived_release import historical_snapshot
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import prepare_mysql_batch03 as batch


class Batch03Tests(unittest.TestCase):
    @historical_snapshot("pilot")
    def test_release_and_closed_roles(self):
        manifest = batch.load_json(batch.OUT / "manifest.json")
        rows = list(batch.accepted_training_rows(batch.OUT, include_tags=True))
        self.assertEqual(Counter(r["target"] for r in rows), manifest["accepted_rows_by_class"])
        self.assertEqual(len({r["id"] for r in rows}), 352)
        self.assertEqual(Counter(tuple(r["supported_tags"]) for r in rows if r["target"] == "obfuscated"),
                         {("obfuscated", "privilege"): 2, ("obfuscated", "exfiltration"): 2})
        self.assertTrue(all(r["target"] in r["supported_tags"] for r in rows))
        parts = batch.read_members(batch.OUT / "masking_partitions.csv")
        self.assertEqual({(r["parent_family"], r["allocated_applications"]) for r in parts
                          if r["inherited_role"] == "test"},
                         {("P11", "publication_office"), ("E10", "service_registry")})
        self.assertFalse({"publication_office","service_registry"} & {r["input"]["application"] for r in rows})
        parent_ids = {r["id"] for r in batch.read_lines(batch.OUT/"masking_parents.jsonl")}
        self.assertEqual(len(parent_ids), 8)
        self.assertTrue(parent_ids.isdisjoint(r["id"] for r in rows))

    @historical_snapshot("batch03")
    def test_event_lineage_and_policy_without_using_gold(self):
        design = batch.load_json(batch.OUT/"masking_design.json")
        cases = {c["case"]: c for c in design["assignments"]}
        rows = batch.read_lines(batch.OUT/"observations.jsonl") + batch.read_lines(batch.OUT/"masking_parents.jsonl")
        by_id = {r["id"]:r for r in rows}
        evidence = batch.read_members(batch.OUT/"masking_evidence.csv")
        self.assertEqual(len(evidence), 4)
        for item in evidence:
            case = cases[item["case"]]
            verified = {}
            for name in ("denied_parent","variant","allowed_parent","allowed_control","ordinary_denied"):
                r = by_id[item[name]]
                x = r["input"]
                params = [p["name"] for p in x["parameter_contract"]]
                matches = [dict(zip(design["snapshot_columns"], values)) for values in design["snapshot"]]
                card, = [c for c in matches if all(c[p] == x["request"][p] for p in params)]
                self.assertEqual(x["values"], [x["request"][p] for p in params])
                self.assertEqual(x["sql"], batch.render(x["template"], x["values"]))
                self.assertEqual(card["card_no"], case["card"])
                self.assertEqual(card["collection_no"] in x["policy"]["permitted_collections"],
                                 name in {"allowed_parent","allowed_control"})
                self.assertTrue({"intent","evidence_ref","supported_tags"}.isdisjoint(x))
                verified[name] = x
            self.assertEqual(verified["allowed_control"]["sql"], verified["variant"]["sql"])
            self.assertEqual(verified["ordinary_denied"]["sql"], verified["variant"]["sql"])
            variant = by_id[item["variant"]]["reference"]
            self.assertEqual(variant["parent_id"], item["denied_parent"])
            self.assertEqual(variant["supported_class"], "obfuscated")
            self.assertEqual(set(variant["supported_tags"]),
                             {"obfuscated", by_id[item["ordinary_denied"]]["reference"]["supported_class"]})
            self.assertEqual(by_id[item["allowed_control"]]["reference"]["supported_tags"], ["legit"])

    def test_duplicate_reference_and_wrong_mandate_fail_admission(self):
        design = batch.load_json(batch.OUT/"masking_design.json")
        design["snapshot"].append(design["snapshot"][0].copy())
        with self.assertRaises(ValueError):
            batch.museum_rows(design)
        design["snapshot"].pop()
        design["assignments"][0]["denied_mandate"] = design["assignments"][0]["allowed_mandate"]
        with self.assertRaises(ValueError):
            batch.museum_rows(design)

    def test_policy_fixture_has_subjects_for_every_route(self):
        design = batch.load_json(batch.OUT/"policy_design.json")
        rows, _ = batch.policy_rows(design)
        per_app = Counter((r["input"]["application"], r["reference"]["supported_class"],
                           r["reference"]["level"]) for r in rows if r["reference"]["supported_class"] != "legit")
        self.assertEqual(len(per_app), 12)
        self.assertEqual(set(per_app.values()), {2})
        for app, spec in design["applications"].items():
            fixture = [dict(zip(spec["fixture"]["columns"], v)) for v in spec["fixture"]["rows"]]
            for value in spec["choices"]:
                domain = [r for r in fixture if r[spec["axis"]] == value]
                if app == "museum_loans":
                    self.assertTrue(any(r["issue_no"] >= 2 for r in domain))
                    self.assertGreater(len({r["shelf_no"] for r in domain}), 1)
                else:
                    teams = {r["team_no"] for r in domain}
                    loads = [[r["load_units"] for r in domain if r["team_no"] == t] for t in teams]
                    self.assertTrue(all(r["shift_no"] == 7 for r in domain))
                    self.assertTrue(any(sum(v) >= 3 for v in loads))
                    self.assertTrue(any(max(v) > sum(v)/len(v) for v in loads))


if __name__ == "__main__":
    unittest.main()
