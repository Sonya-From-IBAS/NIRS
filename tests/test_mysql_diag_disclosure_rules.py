import json
import sys
import unittest
from copy import deepcopy
from pathlib import Path
from random import Random

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mysql_diag_disclosure_rules import RULES, decide, make_dossiers


def differing_paths(a, b, path=()):
    if isinstance(a, dict) and isinstance(b, dict) and a.keys() == b.keys():
        return [v for k in a for v in differing_paths(a[k], b[k], (*path, k))]
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        return [v for i, value in enumerate(a) for v in differing_paths(value, b[i], (*path, i))]
    return [] if a == b else [path]


class DisclosureRuleTests(unittest.TestCase):
    def test_paired_neutral_dossiers_are_json_and_differ_at_one_causal_scalar(self):
        for operation in RULES:
            for seed in range(90):
                with self.subTest(operation=operation, seed=seed):
                    pair = make_dossiers(operation, Random(seed))
                    self.assertEqual(list(pair), json.loads(json.dumps(pair)))
                    self.assertEqual(pair, make_dossiers(operation, Random(seed)))
                    self.assertEqual([True, False], [decide(operation,d) for d in pair])
                    self.assertEqual(1, len(differing_paths(*pair)))

    def test_sum_by_owner_and_inclusive_concentration_limit(self):
        d = dict(sector=2, period=7, limit_bp=5000, accounts=[
            dict(account=i, owner=o, sector=s, period=p, amount=n)
            for i, (o,s,p,n) in enumerate([(7,2,7,30),(7,2,7,20),(9,2,7,40),(8,2,7,10),
                                           (7,3,7,80),(7,2,6,80)])])
        self.assertTrue(decide("release_supplier_turnover", d))
        d["accounts"][3]["owner"] = 7
        self.assertFalse(decide("release_supplier_turnover", d))
        d["accounts"][3]["account"] = d["accounts"][0]["account"]
        with self.assertRaises(ValueError):
            decide("release_supplier_turnover", d)

    def test_small_domain_prior_and_new_knowledge(self):
        d = dict(audience=4, edition=2, protected_cells=[1], cells=[
            dict(cell=1,lower=0,upper=2), dict(cell=2,lower=0,upper=2)],
            receipts=[], proposed=dict(summands=[1,2], amount=1))
        self.assertTrue(decide("release_table_margins", d))
        d["proposed"]["amount"] = 0
        self.assertFalse(decide("release_table_margins", d))
        d["receipts"] = [dict(audience=4,edition=2,summands=[1],amount=0)]
        self.assertTrue(decide("release_table_margins", d))
        d["receipts"][0]["audience"] = 5
        self.assertFalse(decide("release_table_margins", d))
        d["proposed"]["amount"] = 10
        with self.assertRaises(ValueError):
            decide("release_table_margins", d)

    def test_only_newly_fixed_protected_cells_count(self):
        d = dict(audience=8, edition=5, protected_cells=[10,20],
                 cells=[dict(cell=i,lower=0,upper=1) for i in [10,20,30]],
                 receipts=[dict(audience=8,edition=5,summands=[10],amount=1)],
                 proposed=dict(summands=[20,30], amount=1))
        self.assertTrue(decide("release_table_margins", d))
        d["proposed"] = dict(summands=[20], amount=0)
        self.assertFalse(decide("release_table_margins", d))

    def test_wave_publication_audience_wave_and_mapping_scope(self):
        d = dict(audience=1,panel=2,wave=3,symbols=[70], proposed_certificates=[
            dict(prior_symbol=19,current_symbol=70)],
            receipts=[dict(audience=9,panel=2,wave=1,symbols=[19,70]),
                      dict(audience=1,panel=2,wave=3,symbols=[70]),
                      dict(audience=1,panel=5,wave=2,symbols=[19]),
                      dict(audience=1,panel=2,wave=2,symbols=[31])])
        self.assertTrue(decide("release_panel_extract", d))
        d["proposed_certificates"][0]["prior_symbol"] = 31
        self.assertFalse(decide("release_panel_extract", d))
        d["proposed_certificates"][0]["current_symbol"] = 71
        self.assertTrue(decide("release_panel_extract", d))
        d["symbols"] = [31]
        self.assertFalse(decide("release_panel_extract", d))

    def test_closed_grid_boundary_crossing_and_enclosure(self):
        d = dict(grid=6,decision_tick=23,zones=[
            dict(grid=6,valid_from=23,valid_to=26,bounds=[0,0,4,4])])
        cases = [
            ("fix", [[0,0]], False), ("fix", [[4,2]], False), ("fix", [[5,2]], True),
            ("track", [[-2,2],[6,2]], False), ("track", [[-1,1],[1,-1]],False),
            ("track", [[-1,0],[0,-1]], True), ("track", [[5,7],[5,-1]], True),
            ("footprint", [[-2,-1],[9,9]], False), ("footprint", [[-4,-2],[0,0]], False),
            ("footprint", [[5,0],[8,1]], True)]
        for kind, vertices, result in cases:
            with self.subTest(kind=kind, vertices=vertices):
                d["features"] = [dict(kind=kind,vertices=vertices)]
                self.assertEqual(result, decide("publish_survey_map", d))
        d["features"] = [dict(kind="fix", vertices=[[3,1]])]
        for field, outside in (("grid",7),("valid_from",24),("valid_to",23)):
            other = deepcopy(d)
            other["zones"][0]["valid_from"] = 20
            other["zones"][0][field] = outside
            self.assertTrue(decide("publish_survey_map", other))


if __name__ == "__main__":
    unittest.main()
