import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from audit_mysql_diag_r8 import PRIOR, ROOT, _case_groups, _family_intersections, _prior_memberships, _within_batch
from freeze_mysql_diag_r8 import LEVELS, group, source


def example(family, case, number):
    tag = family.lower()
    return dict(id=f"test-event-{number}", parent_id="test-parent-" + case, pair=case,
                family=family, form=tag + "_simple", level="easy", application=tag, operation=tag + "_review",
                component="test/" + tag, sql_sha="exact-" + case, sql_lex="lex-" + tag,
                sql_shape="shape-" + tag, template_shape="template-shape-" + tag)


class BatchIsolationTests(unittest.TestCase):
    def test_synthetic_membership_cardinality_is_checked_after_binding(self):
        # All values are invented digest tokens. No closed cases or study forms are used.
        catalog, members, events = [], [], []
        for i in range(8):
            family = "example" + str(i)
            quota = 22 if i % 4 < 2 else 21
            contract = dict(family=family, application=family, operation=family + "_review",
                            base_per_difficulty=quota, forms=[])
            catalog.append(contract)
            for level in LEVELS:
                form = family + level
                contract["forms"].append(dict(id=form, difficulty=level, sql=form))
                for case_no, size in enumerate([3] * 6 + [2] * 6 + [1] * (quota - 12)):
                    case = f"{form}_{case_no}"
                    for _ in range(size):
                        member = example(family, case, len(members))
                        member.update(form=form, level=level, template_shape=form + "_t", sql_shape=form + "_s",
                                      component=group(contract), source=source(family), role="diagnostic")
                        members.append(member)
                        events.append({"input": {"template": form}})
        result = _within_batch(events, members, catalog)
        self.assertEqual((result["cases"], result["distinct_bound_shapes"]), (516, 24))
        members[0]["sql_shape"] = "alien-bound-shape"
        with self.assertRaisesRegex(ValueError, "Bound statements"):
            _within_batch(events, members, catalog)

    def test_siblings_can_share_a_source_but_separate_cases_must_not(self):
        x = example("A", "first", 1)
        twin = dict(x, id="test-event-2")
        y = example("A", "second", 3)
        self.assertEqual(len(_case_groups([x, twin, y])), 2)
        for field in ("parent_id", "sql_sha", "id"):
            with self.subTest(field=field), self.assertRaises(ValueError):
                _case_groups([x, twin, dict(y, **{field: x[field]})])
        with self.assertRaises(ValueError):
            _case_groups([x, dict(twin, form="different")])
        with self.assertRaises(ValueError):
            _case_groups([x, dict(y, id=x["parent_id"])])

    def test_family_scan_sees_cross_column_shape_and_opaque_identity(self):
        x, y = example("A", "first", 1), example("B", "second", 2)
        self.assertFalse(any(_family_intersections({"A": [x], "B": [y]}).values()))
        y.update(template_shape=x["sql_shape"], pair=x["parent_id"])
        hits = _family_intersections({"A": [x], "B": [y]})
        self.assertEqual(hits["shape"], 1)
        self.assertEqual(hits["cross_role_opaque_id"], 1)

    def test_five_frozen_prior_memberships_must_all_match(self):
        data = {}
        for name in (*PRIOR, "o13", "o14"):
            report = json.loads((ROOT / f"results/mysql_diagnostic_{name}_v1/admission.json").read_bytes())["spec"]
            data[report["release"]] = dict(membership_sha256=report["membership_sha256"],
                                            counts=report["counts"], groups=len(report["groups"]))
        _prior_memberships(data)
        with self.assertRaises(ValueError):
            _prior_memberships(dict(data, unknown_release={}))
        data.pop("mysql-diagnostic-o14-v1")
        with self.assertRaises(ValueError):
            _prior_memberships(data)


if __name__ == "__main__":
    unittest.main()
