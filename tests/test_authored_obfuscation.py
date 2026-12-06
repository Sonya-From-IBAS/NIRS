import json
from hashlib import sha256
import unittest

from data.authored_mysql.obfuscated.prepare import HERE, pair_data, parse, signature


class AuthoredPairs(unittest.TestCase):
    def test_disagreeing_behavior_on_empty_and_null_is_rejected(self):
        sqls=("SELECT COALESCE(mark_txt,'') AS value_tag FROM sample_label;",
              "SELECT TRIM(mark_txt) AS value_tag FROM sample_label;")
        with self.assertRaisesRegex(ValueError,"value disagreement"):
            pair_data(sqls,"text","labels","basic","fixture",(1,2))

    def test_expression_view_ignores_names_but_preserves_repeated_values(self):
        def view(expr, rel="sample_x"):
            return signature(parse(f"SELECT {expr} AS note FROM {rel}"))
        self.assertEqual(view("a_n + 4 - 4"), view("box_n + 6 - 6","sample_y"))
        self.assertNotEqual(view("a_n + 4 - 4"), view("a_n + 4 - 3"))
        self.assertNotEqual(view("a_n + a_n"), view("a_n + b_n"))

    def test_different_sources_and_multiple_statements_are_rejected(self):
        with self.assertRaisesRegex(ValueError,"different source"):
            pair_data(("SELECT a_n AS test_val FROM sample_a","SELECT a_n AS test_val FROM sample_b"),
                      "numeric","a","b","fixture",(1,2))
        with self.assertRaisesRegex(ValueError,"one SELECT"):
            parse("SELECT a_n AS test_val FROM sample_a; SELECT 1")

    def test_quantity_bounds_must_be_visible_when_wider_values_disagree(self):
        samples=("SELECT CAST(qty_n AS CHAR) AS label FROM sample_x",
                 "SELECT LEFT(CAST(qty_n AS CHAR),1) AS label FROM sample_x")
        def verify(sqls):
            return pair_data(sqls,"display","labels","basic","fixture",(1,2))
        self.assertEqual(verify(samples)["wider"],"different")
        constraint=" WHERE (qty_n BETWEEN 0 AND 9 OR qty_n IS NULL)"
        with self.assertRaisesRegex(ValueError,"different input filters"):
            verify((samples[0],samples[1]+constraint))
        checked=verify(tuple(s+constraint for s in samples))
        self.assertEqual(checked["bounded"],["qty_n"])
        self.assertEqual(checked["wider"],"explicit_range")


class ReleasedCorpus(unittest.TestCase):
    def test_hashes_classes_and_group_separation(self):
        audit=json.loads((HERE/"audit.json").read_bytes())
        self.assertEqual(audit["pilot"]["rows"],300)
        self.assertEqual(audit["full"]["unique_sql"],4000)
        for fname,expected in (audit["source_sha256"]|audit["exports_sha256"]).items():
            self.assertEqual(sha256((HERE/fname).read_bytes()).hexdigest(),expected)
        def read(fname):
            return [json.loads(s) for s in (HERE/fname).read_bytes().splitlines()]
        infos={r["record_id"]:r for r in read("lineage.jsonl")}
        seen,owners,pairs=set(),{},{}
        for split in ("train","validation","test"):
            for record in read(split+".jsonl"):
                self.assertEqual(set(record),{"sql","obfuscated","record_id"})
                key=record["record_id"]
                self.assertNotIn(key,seen)
                seen.add(key)
                self.assertEqual(sha256(record["sql"].encode()).hexdigest(),key)
                info=infos[key]
                self.assertEqual(info["split"],split)
                for group in (("domain",info["domain"]),("source",info["table"]),
                              ("family",info["scenario"],info["family"]),("pair",info["pair_id"])):
                    self.assertEqual(owners.setdefault(group,split),split)
                pairs.setdefault(info["pair_id"],{})[record["obfuscated"]]=(split,info["shape_id"])
        self.assertEqual(seen,set(infos))
        self.assertEqual(len(seen),4000)
        self.assertEqual(len(pairs),2000)
        forms={}
        for pair in pairs.values():
            self.assertEqual(set(pair),{0,1})
            split,clear=pair[0]
            which,opaque=pair[1]
            self.assertEqual(split,which)
            self.assertEqual(forms.setdefault((clear,opaque),split),split)
