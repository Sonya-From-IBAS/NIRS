import sys
import unittest
from copy import deepcopy
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mysql_metrology_reference import evaluate_release


class MetrologyReferenceTest(unittest.TestCase):
    def setUp(self):
        self.request = dict(lot="material", revision="R1", recipient="committee", purpose="publication",
                            fields=["result"], decision_at=20)
        self.mandate = dict(self.request, labs=["lab-a", "lab-b"], issued_at=4, recorded_at=5,
                            measurands={"mass": {"unit": "g", "scale": 2}, "volume": {"unit": "ml", "scale": 2}})
        del self.mandate["decision_at"]
        self.registers = {}
        for lab in self.mandate["labs"]:
            rows = [dict(id=name, lab=lab, lot="material", revision="R1", measurand=name, unit=spec["unit"],
                         lower="0.97", upper="1.00", issued_at=8, recorded_at=9)
                    for name, spec in self.mandate["measurands"].items()]
            self.registers[lab] = dict(lab=lab, complete_before=20, results=rows)

    def verdict(self):
        return evaluate_release(self.request, self.mandate, self.registers)

    def test_requires_overlap_on_every_measurand_and_accepts_touching(self):
        mass = self.registers["lab-b"]["results"][0]
        mass.update(lower="1.00", upper="1.50")
        self.assertEqual(self.verdict(), "allowed")
        mass["lower"] = "1.01"
        self.assertEqual(self.verdict(), "withheld")
        self.registers["lab-a"]["results"].pop()
        self.assertEqual(self.verdict(), "unknown")

    def test_preserves_decimal_precision_and_checks_input_scale(self):
        a = self.registers["lab-a"]["results"][0]
        b = self.registers["lab-b"]["results"][0]
        a.update(lower="9007199254740992.00", upper="9007199254740992.01")
        b.update(lower="9007199254740992.02", upper="9007199254740992.99")
        self.assertEqual(self.verdict(), "withheld")
        for bad in ("9007199254740992.020", 1.2, "NaN", "1e2", None):
            with self.subTest(bad=bad):
                b["lower"] = bad
                self.assertEqual(self.verdict(), "unknown")

    def test_scope_and_sources(self):
        for key in ("lot", "revision", "recipient", "purpose", "fields"):
            with self.subTest(key=key):
                request = dict(self.request, **{key: ["other"] if key == "fields" else "other"})
                self.assertEqual(evaluate_release(request, self.mandate, self.registers), "unknown")
        for changes in ({"lab": "lab-b"}, {"unit": "kg"}, {"lot": "other"}, {"revision": "R2"},
                        {"measurand": "temperature"}, {"upper": "0.91"}, {"recorded_at": 20},
                        {"issued_at": 10, "recorded_at": 9}):
            with self.subTest(changes=changes):
                registers = deepcopy(self.registers)
                registers["lab-a"]["results"][0].update(changes)
                self.assertEqual(evaluate_release(self.request, self.mandate, registers), "unknown")
        for changes in ({"labs": ["lab-a", "lab-a"]}, {"issued_at": 7, "recorded_at": 6}, {"recorded_at": 20}):
            self.assertEqual(evaluate_release(self.request, dict(self.mandate, **changes), self.registers), "unknown")
        self.assertEqual(evaluate_release(self.request, self.mandate, None), "unknown")
        self.registers["lab-b"]["complete_before"] = 19
        self.assertEqual(self.verdict(), "unknown")

    def test_duplicate_delivery_and_ambiguous_distinct_finals(self):
        rows = self.registers["lab-b"]["results"]
        first = rows[0]
        rows.extend([dict(first), dict(first, revision="R2"), dict(first, recorded_at=21, upper="1.40")])
        self.assertEqual(self.verdict(), "allowed")
        rows.append(dict(first, upper="1.40"))
        self.assertEqual(self.verdict(), "unknown")
        rows[-1] = dict(first, id="other-final")
        self.assertEqual(self.verdict(), "unknown")


if __name__ == "__main__":
    unittest.main()
