import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import verify_mysql_p10_evidence as verifier


def appointment(number, start, end, pool=9, known=1):
    return dict(assignment_no=number, pool_no=pool, assignee_no=20+number, start_minute=start,
                end_minute=end, recorded_minute=known)


def observation(assignments, slot=1):
    template = "SELECT ? AS request_no, ? AS pool_no"
    return dict(dialect="mysql-8.4", application="equipment_loan_office", operation=verifier.OPERATION,
                operation_version=1, actor_role="custody_operator", technical_permission=verifier.OPERATION,
                handler={"effect":"assign_entitlement"}, template=template, sql=f"SELECT {slot} AS request_no, 9 AS pool_no",
                parameter_contract=[{"name":"request_no", "type":"INT"}, {"name":"pool_no", "type":"INT"}],
                parameter_origin="provided", values=[slot, 9], decision_sequence=2,
                request=dict(request_no=slot, pool_no=9, assignee_no=17, start_minute=20, end_minute=30, decision_minute=10),
                policy={"pool_no":9, "max_concurrent":2},
                custody_snapshot=dict(source="custody_registry", as_of_minute=10, sequence=1, complete=True,
                                      assignments=assignments))


class EvidenceTests(unittest.TestCase):
    def test_scoped_peak_counts_simultaneity_not_all_overlaps(self):
        periods = [appointment(1, 11, 20), appointment(2, 20, 25), appointment(3, 25, 30),
                   appointment(4, 30, 35), appointment(5, 15, 32, pool=10)]
        raw = observation(periods)
        self.assertEqual(verifier.evidence_peak(raw), 1)
        periods.append(appointment(6, 24, 26))
        self.assertEqual(verifier.evidence_peak(raw), 2)
        self.assertEqual(verifier.evidence_peak(observation([])), 0)

    def test_partial_future_or_malformed_registry_cannot_authorize(self):
        for appointments in ([appointment(1, 18, 30, known=11)], [appointment(1, 23, 23)],
                             [appointment(1, 17, 27), appointment(1, 18, 25)],
                             [appointment(1, True, 27)]):
            with self.subTest(assignments=appointments), self.assertRaises(ValueError):
                verifier.evidence_peak(observation(appointments))
        for key, value in (("as_of_minute", 11), ("complete", False), ("sequence", 2)):
            raw = observation([])
            raw["custody_snapshot"][key] = value
            with self.subTest(field=key), self.assertRaises(ValueError):
                verifier.evidence_peak(raw)

    def test_input_binds_and_aggregate_labels_are_audited(self):
        events, forms, cases = [], [], []
        for i in range(6):
            form = f"form{i}"
            level = ("easy", "medium", "hard")[i//2]
            for side, label in enumerate(("legit", "privilege")):
                # Only one registered end changes. At first it touches request start.
                raw = observation([appointment(1, 18, 30), appointment(2, 11, 20+side)], i+1)
                raw["request"].update(start_minute=130, end_minute=140)
                for assignment in raw["custody_snapshot"]["assignments"]:
                    assignment["start_minute"] += 110
                    assignment["end_minute"] += 110
                ref = dict(pair=f"pair{i}", family="P10", role="diagnostic", parent_id=None,
                           level=level, form=form, source="mysql-diagnostic-p10-scenario-v1",
                           supported_tags=[label], peak_existing=1+side)
                events.append(dict(id=f"id{i}_{side}", input=raw, target=label, reference=ref,
                                   group="diagnostic/equipment_loan_office/P10"))
            forms.append(dict(name=form, level=level, sql=raw["template"]))
            cases.append(dict(request_no=i+1, pool_no=9, assignee_no=17, decision_minute=10, cap=2,
                              duration=10, form=form, intervals=[[0,-2,10],[0,-9,0]], change=[1,"end_minute",1]))
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/"design.json"
            p.write_text(json.dumps({"forms":forms, "cases":cases}), encoding="utf-8")
            with patch.object(verifier, "DESIGN", p):
                self.assertEqual(verifier.verify_events(events)["by_class"], {"legit":6, "privilege":6})
                changes = ((("target",), "privilege"), (("id",), events[-1]["id"]),
                           (("input", "policy", "class"), "legit"), (("input", "sql"), "unbound"),
                           (("input", "values"), [True, 9]), (("reference", "parent_id"), "another"))
                for keys, value in changes:
                    modified = copy.deepcopy(events)
                    dest = modified[0]
                    for k in keys[:-1]:
                        dest = dest[k]
                    dest[keys[-1]] = value
                    with self.subTest(keys=keys), self.assertRaises(ValueError):
                        verifier.verify_events(modified)


if __name__ == "__main__":
    unittest.main()
