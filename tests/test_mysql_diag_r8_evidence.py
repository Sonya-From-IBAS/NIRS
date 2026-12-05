import json
import sys
import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import freeze_mysql_diag_r8 as frozen
from collect_mysql_diag_r8 import collect
from verify_mysql_diag_r8 import check_quota, index, verify_case


class SharedBatchEvidenceTests(unittest.TestCase):
    """Neutral public case names avoid any production assignments or observations."""

    def fixture(self, op="release_supplier_turnover", mode="complete", kind="trio", render="pending"):
        contract = next(c for c in frozen.contracts() if c["operation"] == op)
        form = contract["forms"][0]
        actions = frozen.ACTIONS[kind]
        case = dict(id="example-qa-case", request_no=12, revision_no=3, decision_at=105,
                    events=[dict(id="example-"+act, action=act) for act in actions],
                    coverage=mode, form=form["id"], operation=op, difficulty=form["difficulty"], kind=kind,
                    display=render)
        with TemporaryDirectory() as work:
            path = Path(work)/"neutral.json"
            path.write_text(json.dumps({"cases":[case]}), encoding="utf-8")
            events, witnesses = collect(path)
        return case, contract, form, index(events), index(witnesses)

    def test_matched_neutral_fixtures_across_operations(self):
        for operation in frozen.BASE:
            for kind, render, coverage in zip(("single","pair","trio"),frozen.RENDER,frozen.COVERAGE):
                with self.subTest(operation=operation,kind=kind):
                    fixture = self.fixture(operation,coverage,kind,render)
                    siblings, parents = verify_case(*fixture)
                    self.assertEqual(len(frozen.ACTIONS[kind]), len(siblings))
                    self.assertEqual(2 if kind == "trio" else 1, len(parents))

    def test_disallow_reference_leak_and_misbound_input(self):
        fields = [("input","dossier"), ("input","values"), ("reference","supported_tags"),
                  ("reference","parent_id"), ("input","sql"), ("input","snapshot_at")]
        for section,key in fields:
            with self.subTest(section=section,key=key):
                *prefix, records, witnesses = self.fixture()
                row = records["example-study"][section]
                if key == "dossier":
                    row[key]["adjudication"] = "denied"
                elif key == "values":
                    row[key][0] = True
                elif key == "supported_tags":
                    row[key] = ["obfuscated"]
                else:
                    row[key] = "altered"
                with self.assertRaises((ValueError,TypeError)):
                    verify_case(*prefix, records, witnesses)

    def test_evidence_from_wrong_scope_source_or_time_is_rejected(self):
        for section,key in (("completion","completed_at"),("completion","observation_id"),
                            ("completion","producer"),("completion","card_sha256"),
                            ("work_order","issued_at"),("work_order","revision_no"),
                            ("original","snapshot_at"),("previous_card","revision_no")):
            with self.subTest(section=section,key=key):
                *prefix, records, witnesses = self.fixture()
                row = witnesses["example-routine"][section]
                row[key] = "wrong"
                with self.assertRaises(ValueError):
                    verify_case(*prefix, records, witnesses)

    def test_singleton_requires_counterfactual_flipping_the_source_verdict(self):
        *prefix, records, witnesses = self.fixture(kind="single")
        witness = witnesses["example-fault"]
        before = records["example-fault"]["input"]["presentation"]["before"]["value"]
        witness["counterfactual_value"] = before
        with self.assertRaises(ValueError):
            verify_case(*prefix,records,witnesses)

    def test_reference_requires_linked_source_snapshot(self):
        *prefix, records, witnesses = self.fixture()
        witnesses["example-routine"]["source_snapshot"] = witnesses["example-fault"]["source_snapshot"]
        with self.assertRaises(ValueError):
            verify_case(*prefix,records,witnesses)

    def test_reject_wrong_rendering_or_coverage(self):
        case, contract, form, records, witnesses = self.fixture(mode="partial",kind="pair",render="previous_card")
        records["example-study"]["input"]["service_log"]["station"] = "reader"
        with self.assertRaises(ValueError):
            verify_case(case,contract,form,records,witnesses)
        case, contract, form, records, witnesses = self.fixture(mode="unavailable",kind="pair",render="no_cell")
        records["example-fault"]["input"]["presentation"]["after"]["value"] = None
        with self.assertRaises(ValueError):
            verify_case(case,contract,form,records,witnesses)

    def test_crossed_quota_cells_detect_aggregation_errors(self):
        cases = []
        for op,(_,base) in frozen.BASE.items():
            for level in frozen.LEVELS:
                for kind,n in (("trio",6),("pair",6),("single",base-12)):
                    cases.extend(dict(operation=op,difficulty=level,kind=kind,
                                      coverage=frozen.COVERAGE[i%3],display=frozen.RENDER[i%3])
                                 for i in range(n))
        check_quota(cases)
        damaged = deepcopy(cases)
        damaged[0]["coverage"], damaged[7]["coverage"] = damaged[7]["coverage"], damaged[0]["coverage"]
        with self.assertRaises(ValueError):
            check_quota(damaged)


if __name__ == "__main__":
    unittest.main()
