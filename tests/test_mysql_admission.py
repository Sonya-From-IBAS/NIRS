import csv
import gzip
import sys
import unittest
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from audit_mysql_admission import LABELS, OUT, PUBLIC, WORKING, table


class MySQLAdmissionTests(unittest.TestCase):
    def test_ids_coverage_and_group_integrity(self):
        ids, linked, counts = set(), {}, Counter()
        with gzip.open(OUT / "members.csv.gz", "rt", encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                self.assertNotIn(r["id"], ids)
                ids.add(r["id"])
                for key in [("application", r["application"]), ("pair", r["pair"]), ("shape", r["sql_shape"]),
                            ("shape", r["template_shape"]), ("exact", r["sql_sha"]), ("prior_group", r["old_group"])]:
                    if key[1]:
                        self.assertEqual(linked.setdefault(key, r["component"]), r["component"])
                if r["status"] in WORKING:
                    self.assertEqual(r["has_supplied_params"], "1")
                    counts["provided", r["label"]] += 1
                if r["status"] in WORKING | {PUBLIC}:
                    counts["with_public", r["label"]] += 1
                if r["status"] == PUBLIC:
                    self.assertEqual(r["has_supplied_params"], "0")
                if r["source_label"] == "obfuscated":
                    self.assertEqual((r["status"], r["masking_review"]), ("legacy_missing_contract", "mechanism_only"))
        self.assertEqual(len(ids), 54128)
        for r in table(OUT / "coverage.csv"):
            self.assertEqual(int(r["rows"]), counts[r["scope"], r["label"]])
        reserve = table(OUT / "independent/candidate_ids.csv")
        self.assertEqual(len(reserve), 50)
        self.assertFalse(ids.intersection(r["id"] for r in reserve))

    def test_probe_denominators_and_missing_training_class(self):
        sizes = {"provided": 2512, "with_public": 53756, "known_context_attacks": 216}
        rows = table(OUT / "availability_scores.csv")
        cm = table(OUT / "availability_confusion.csv")
        for r in [v for v in rows if v["component"] == "ALL"]:
            group = [v for v in rows if v["component"] != "ALL" and (v["cohort"], v["model"]) == (r["cohort"], r["model"])]
            self.assertEqual(len(group), 7)
            self.assertEqual(sum(int(v["rows"]) for v in group), sizes[r["cohort"]])
            self.assertEqual(sum(bool(g["missing_in_fit"]) for g in group), int(r["cohort"] != "known_context_attacks"))
            class_rows = [v for v in cm if v["component"] == "ALL" and (v["cohort"], v["model"]) == (r["cohort"], r["model"])]
            self.assertEqual(sum(sum(int(v[l]) for l in LABELS) for v in class_rows), sizes[r["cohort"]])
            f1s = []
            for v in class_rows:
                label = v["label"]
                f1s.append(2 * int(v[label]) / (sum(int(v[l]) for l in LABELS) + sum(int(c[label]) for c in class_rows)))
            self.assertAlmostEqual(sum(f1s) / len(f1s), float(r["macro_f1"]))


if __name__ == "__main__":
    unittest.main()
