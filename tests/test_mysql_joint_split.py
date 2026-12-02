import csv
import gzip
import hashlib
import json
import sys
import unittest
from collections import Counter
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from prepare_mysql_joint_split import GroupGraph, LABELS, OUT, ROLES, load_partition


class JointSplitTests(unittest.TestCase):
    def test_connections_include_indirect_bridges(self):
        graph=GroupGraph()
        graph.attach("old-a","shape","sql-shape-a")
        graph.attach("old-b","shape","sql-shape-a")
        graph.attach("old-b","application","app-b")
        graph.attach("new","application","app-b")
        graph.attach("separate","shape","other")
        groups=graph.components()
        self.assertEqual(groups["new"],groups["old-a"])
        self.assertNotEqual(groups["new"],groups["separate"])

    def test_published_membership_and_missingness(self):
        report=json.loads((OUT/"audit.json").read_bytes())
        path=OUT/"members.csv.gz"
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),report["membership_artifact"])
        with gzip.open(path,"rt",encoding="utf-8") as f:
            members=list(csv.DictReader(f))
        self.assertEqual(len({r["id"] for r in members}),len(members))
        seen={}
        for r in members:
            self.assertEqual(seen.setdefault(r["component"],r["role"]),r["role"])
        for role in ROLES:
            part=[r for r in members if r["role"]==role]
            counts=Counter(r["label"] for r in part)
            self.assertEqual({k:counts[k] for k in LABELS},report["counts"][role])
        lacking=[r for r in members if r["role"]=="train" and r["policy"]=="0"]
        self.assertEqual(Counter(r["label"] for r in lacking),{"legit":1040,"sqli":1040})
        self.assertEqual(report["missing"],{"train":[],"validation":["sqli"],"test":["sqli"]})
        self.assertTrue(all(not any(v.values()) for v in report["cross_role_intersections"].values()))
        with self.assertRaises(ValueError):
            list(load_partition("diagnostic"))
