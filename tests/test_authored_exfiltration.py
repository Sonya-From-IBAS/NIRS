import hashlib
import json
from pathlib import Path
import unittest

from data.authored_mysql.exfiltration.report_check import check, section


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/authored_mysql/exfiltration"


class AuthoredReportSemantics(unittest.TestCase):
    def test_unknown_revision_and_zero_are_distinct(self):
        policy, spec = section("# revision toy.cards cardnum tray seqno width vnum pnum")
        good = "SELECT AVG(width) FROM toy.cards WHERE vnum = pnum;"
        check(good, policy, spec, "legit")
        bad = "SELECT AVG(width) FROM toy.cards WHERE COALESCE(vnum,0) = pnum;"
        with self.assertRaisesRegex(ValueError, "zero_boundary"):
            check(bad, policy, spec, "legit")

    def test_independent_public_fields_and_bounded_witness(self):
        policy, spec = section("# publication toy.cards cardnum tray seqno width issued")
        evidence, _, roles, _ = check("SELECT tray, COUNT(*) FROM toy.cards GROUP BY tray;",
                                      policy, spec, "legit")
        self.assertFalse(roles["mentions_measurement"])
        self.assertIsNone(evidence["unknown"]["witness"])
        evidence, _, _, _ = check("SELECT MAX(width) AS size_mm FROM toy.cards;",
                                  policy, spec, "exfiltration")
        for result in evidence.values():
            self.assertIn(result["witness"]["alternative"], range(101))

    def test_qualified_and_unqualified_forms_keep_inner_scope(self):
        policy, spec = section("# consent toy.cards cardnum tray seqno width public_ok")
        short = "SELECT AVG(width) FROM (SELECT * FROM toy.cards WHERE public_ok=1) AS subset;"
        long = ("SELECT AVG(s.width) AS mean_width FROM "
                "(SELECT * FROM toy.cards AS c WHERE c.public_ok=1) AS s;")
        self.assertEqual(check(short,policy,spec,"legit"), check(long,policy,spec,"legit"))


class AuthoredExfiltrationRelease(unittest.TestCase):
    def test_export_is_the_exact_source_and_domains_stay_together(self):
        audit = json.loads((DATA/"audit.json").read_bytes())
        self.assertEqual(audit["pilot"]["rows"],300)
        self.assertEqual(audit["full"]["labels"],{"legit":2000,"exfiltration":2000})
        self.assertEqual(audit["full"]["cross_label_feature_masks"],0)
        for name, digest in audit["exports_sha256"].items():
            self.assertEqual(hashlib.sha256((DATA / name).read_bytes()).hexdigest(), digest)
        sources = {}
        for name, digest in audit["full"]["files_sha256"].items():
            data = (DATA/name).read_bytes()
            self.assertEqual(hashlib.sha256(data).hexdigest(),digest)
            sources[name] = data.decode("utf-8-sig").splitlines()
        lineage = [json.loads(x) for x in (DATA/"lineage.jsonl").read_bytes().splitlines()]
        by_id = {r["record_id"]:r for r in lineage}
        self.assertEqual(len(by_id),4000)
        self.assertEqual(len(lineage),len(by_id))
        groups, pairs, seen = {}, {}, set()
        for split in ("train","validation","test"):
            labels = []
            for line in (DATA/f"{split}.jsonl").read_bytes().splitlines():
                row = json.loads(line)
                self.assertEqual(set(row),{"sql","sql_class","record_id"})
                rid, sql, label = row["record_id"],row["sql"],row["sql_class"]
                self.assertNotIn(rid,seen)
                seen.add(rid)
                info = by_id[rid]
                self.assertEqual(info["split"], split)
                self.assertEqual(hashlib.sha256(sql.encode()).hexdigest(),rid)
                self.assertEqual(sources[info["source_file"]][info["source_line"]-1],sql)
                schema = info["relation"].split(".")[0]
                self.assertEqual(groups.setdefault(schema,split),split)
                pairs.setdefault(info["pair_id"],[]).append((split,label))
                for evidence in info["evidence"].values():
                    self.assertEqual(evidence["label"],label)
                    self.assertEqual(evidence["witness"] is None, label=="legit")
                labels.append(label)
            self.assertTrue(labels)
            self.assertEqual(labels.count("legit"), labels.count("exfiltration"))
        self.assertEqual(seen,set(by_id))
        self.assertEqual(len(pairs),2000)
        for members in pairs.values():
            self.assertEqual(len({s for s,_ in members}),1)
            self.assertCountEqual([label for _,label in members],["legit","exfiltration"])
