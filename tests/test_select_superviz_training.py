import csv
import gzip
import hashlib
import sys
import unittest
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from select_superviz_training import APPLICATIONS, select_training


def fixture():
    rows = []
    for app in APPLICATIONS:
        for operation, controls, attacks in (("short", 1, 4), ("long", 5, 6), ("controls_only", 8, 0)):
            for label, amount in (("legit", controls), ("sqli", attacks)):
                for i in range(amount):
                    oid = f"{app}-{operation}-{label}-{i}"
                    rows.append(dict(id=oid, source="superviz26", application=app, operation=operation,
                                     status="logged_sql_control", previous_role="train", label=label,
                                     sql_sha=oid, campaign=f"{operation}-{i%3}" if label=="sqli" else ""))
    return rows


class SupervizSelectionTests(unittest.TestCase):
    def test_matched_operations_campaign_rotation_and_repeatability(self):
        rows = fixture()
        excluded = [dict(rows[0], id="closed", previous_role="opened_regression"),
                    dict(rows[0], id="other", source="text_dev")]
        selected = select_training(rows+excluded, quota=4)
        self.assertEqual(selected, select_training(reversed(rows), quota=4))
        admitted = [r for r in rows if r["id"] in selected]
        for app in APPLICATIONS:
            local = [r for r in admitted if r["application"] == app]
            self.assertEqual(Counter((r["operation"],r["label"]) for r in local),
                {("short","legit"):1, ("short","sqli"):1, ("long","legit"):3, ("long","sqli"):3})
            self.assertEqual(len({r["campaign"] for r in local if r["label"]=="sqli" and r["operation"]=="long"}),3)

    def test_duplicate_handling_and_insufficient_support(self):
        rows = fixture()
        original = next(r for r in rows if r["operation"]=="short" and r["label"]=="legit")
        clone = dict(original,id="distinct_source_id")
        selected = select_training([*rows, clone], quota=6)
        self.assertEqual(len({original["id"],clone["id"]} & selected),1)
        with self.assertRaisesRegex(ValueError,"Conflicting labels"):
            select_training([*rows, dict(clone,label="sqli",campaign="different")], quota=1)
        with self.assertRaisesRegex(ValueError,"only 6 matched pairs"):
            select_training([*rows, clone], quota=7)

    def test_frozen_inventory_and_default_quota(self):
        with gzip.open(ROOT/"results/mysql_admission/members.csv.gz","rt",encoding="utf-8-sig",newline="") as stream:
            ledger=list(csv.DictReader(stream))
        selected=select_training(ledger)
        admitted=[r for r in ledger if r["id"] in selected]
        self.assertEqual(len(selected),1400)
        self.assertEqual(hashlib.sha256("\n".join(sorted(selected)).encode()).hexdigest(),
                         "95dd1851fe2255811391ca28340cb9ccb684e349259ade99d407646066b52caf")
        self.assertEqual(len({r["sql_sha"] for r in admitted}),1400)
        self.assertEqual({(r["source"],r["previous_role"]) for r in admitted},{("superviz26","train")})
        for app, operations in zip(APPLICATIONS,(35,31)):
            local=[r for r in admitted if r["application"]==app]
            legit=Counter(r["operation"] for r in local if r["label"]=="legit")
            sqli=Counter(r["operation"] for r in local if r["label"]=="sqli")
            self.assertEqual(legit,sqli)
            self.assertEqual((sum(sqli.values()),len(sqli)),(350,operations))
