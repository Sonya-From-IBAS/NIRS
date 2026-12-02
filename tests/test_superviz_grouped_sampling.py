import csv
import gzip
import sys
import unittest
from collections import Counter
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from superviz_grouped_sampling import APPLICATIONS, HASHES, PARTS, _components, select_grouped


def fixture_row(app, op, label, previous_role, index=0):
    operation = f"{app}:{op}"
    oid = f"{operation}:{label}:{index}"
    row = dict(id=oid, source="superviz26", status="logged_sql_control", application=app,
               operation=operation, label=label, campaign=f"campaign-{op}" if label=="sqli" else "",
               previous_role=previous_role, evaluated_in_db="0")
    for kind in HASHES:
        row["sql_"+kind] = f"{kind}/sql/{oid}"
        row["template_"+kind] = f"{kind}/tmpl/{operation}"
    return row


def inventory_fixture():
    rows = []
    for app in APPLICATIONS:
        for operation, role in (("train-op","train"), ("hold-a","calibration"), ("hold-b","calibration")):
            for label in ("legit","sqli"):
                rows.append(fixture_row(app,operation,label,role))
    return rows


class GroupedSamplingTests(unittest.TestCase):
    def test_components_include_transitive_edges_on_unselected_rows(self):
        a = fixture_row("sakila","a","legit","train")
        b = fixture_row("sakila","b","legit","calibration")
        c = fixture_row("OurAirports","c","legit","calibration")
        extra = fixture_row("OurAirports","free","legit","train")
        b["sql_shape"] = a["template_shape"]
        c["sql_lex"] = b["sql_lex"]
        groups = _components([c,extra,b,a])
        self.assertEqual(groups["sakila","sakila:a"], groups["OurAirports","OurAirports:c"])
        self.assertNotEqual(groups["sakila","sakila:a"], groups["OurAirports","OurAirports:free"])

    def test_selection_reproducibility_and_inadequate_group_support(self):
        rows = inventory_fixture()
        ids = {r["id"] for r in rows if r["previous_role"]=="train"}
        quota = dict.fromkeys(PARTS,1)
        first = select_grouped(rows,old_train_ids=ids,quotas=quota)
        self.assertEqual(first,select_grouped(reversed(rows),old_train_ids=ids,quotas=quota))
        self.assertEqual(Counter(first[0].values()),dict.fromkeys(PARTS,4))
        compromised = dict(rows[-1], sql_lex=rows[0]["template_lex"])
        with self.assertRaisesRegex(ValueError,"Insufficient holdout"):
            select_grouped([*rows[:-1],compromised],old_train_ids=ids,quotas=quota)

    def test_external_context_fingerprints_are_removed_before_sampling(self):
        rows = inventory_fixture()
        duplicate = dict(rows[0], id="another-control", sql_sha="reserved-source-sha", sql_shape="reserved-shape")
        roles, _, summary = select_grouped([*rows,duplicate],old_train_ids=(),quotas=dict.fromkeys(PARTS,1),
                                          excluded_fingerprints={("shape","reserved-shape")})
        self.assertNotIn(duplicate["id"], roles)
        self.assertEqual(summary["inventory_rows"],len(rows)+1)
        self.assertEqual(summary["inventory_components"],6)

    def test_pinned_inventory_matches_by_operation_and_protects_prior_training(self):
        with gzip.open(ROOT/"results/mysql_admission/members.csv.gz","rt",encoding="utf-8-sig",newline="") as stream:
            ledger = list(csv.DictReader(stream))
        with gzip.open(ROOT/"results/mysql_superviz_split/members.csv.gz","rt",encoding="utf-8-sig",newline="") as stream:
            prior = {r["id"] for r in csv.DictReader(stream) if r["source"]=="superviz26"}
        roles, groups, audit = select_grouped(ledger,old_train_ids=prior)
        self.assertEqual((audit["inventory_rows"],audit["inventory_components"]),(25733,55))
        selected = [r for r in ledger if r["id"] in roles]
        self.assertEqual(len(selected),2000)
        self.assertEqual(len({r["sql_sha"] for r in selected}),2000)
        previous = [r for r in ledger if r["source"]=="superviz26" and r["application"] in APPLICATIONS
                    and r["previous_role"]=="train"]
        def observable_keys(rows):
            return {(kind,r[p+kind]) for r in rows for p in ("sql_","template_") for kind in HASHES}
        old_inputs = observable_keys(previous)
        group_roles = {}
        role_inputs = {}
        for part, quota in zip(PARTS,(350,75,75)):
            part_rows = [r for r in selected if roles[r["id"]]==part]
            role_inputs[part] = observable_keys(part_rows)
            for r in part_rows:
                self.assertEqual(group_roles.setdefault(groups[r["id"]],part),part)
            for app in APPLICATIONS:
                rows = [r for r in part_rows if r["application"]==app]
                positive = Counter(r["operation"] for r in rows if r["label"]=="sqli")
                negative = Counter(r["operation"] for r in rows if r["label"]=="legit")
                self.assertEqual(positive,negative)
                self.assertEqual(sum(positive.values()),quota)
            if part!="train":
                self.assertTrue(role_inputs[part].isdisjoint(old_inputs))
                self.assertTrue(prior.isdisjoint(r["id"] for r in part_rows))
        for a,b in combinations(PARTS,2):
            self.assertTrue(role_inputs[a].isdisjoint(role_inputs[b]))


if __name__=="__main__":
    unittest.main()
