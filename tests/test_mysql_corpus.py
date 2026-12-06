import sys
import unittest
if __package__:
    from .archived_release import historical_snapshot
else:
    from archived_release import historical_snapshot
from collections import Counter
from copy import deepcopy
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from mysql_corpus_design import OUT, ROLES, legacy, quota_plan, read_gz
from mysql_corpus_events import verify_case
from mysql_corpus_features import relationships
from prepare_mysql_corpus import construct, design, load_rows


class CorpusTests(unittest.TestCase):
    @historical_snapshot("corpus")
    def test_scored_membership_and_disjoint_sources(self):
        ids, parents, components = set(), set(), set()
        for role,n in zip(ROLES,(700,150,150)):
            records=list(load_rows(role))
            self.assertEqual(Counter(r["target"] for r in records),
                             dict(legit=3*n,privilege=n,exfiltration=n,obfuscated=n))
            local={r["id"] for r in records}
            groups={r["group"] for r in records}
            self.assertTrue(ids.isdisjoint(local) and components.isdisjoint(groups))
            components.update(groups)
            ids.update(local)
            parents.update(r["id"] for r in read_gz(OUT/role/"parents.jsonl.gz"))
        self.assertEqual((len(ids),len(parents)),(6000,2000))
        self.assertTrue(ids.isdisjoint(parents))
        self.assertTrue({r["id"] for r in legacy()}<=ids)
        with self.assertRaises(ValueError):
            list(load_rows("diagnostic"))

    def test_relationships_do_not_depend_on_annotation(self):
        case=next(r for r in design("train") if r["family"]=="O03")
        scored,parents,snap=construct(case,quota_plan()[0])
        a,b=[r["input"] for r in scored]
        self.assertEqual(a["sql"],b["sql"])
        self.assertNotEqual(relationships(a),relationships(b))
        self.assertEqual(scored[1]["reference"]["supported_tags"],["obfuscated","privilege"])
        broken=deepcopy(scored)
        broken[1]["reference"]["supported_class"]="legit"
        with self.assertRaises(ValueError):
            verify_case(case,snap,broken,parents)
        bad_catalog=deepcopy(snap)
        bad_catalog["directory"]*=2
        with self.assertRaises(ValueError):
            verify_case(case,bad_catalog,scored,parents)
        wrong_parent=deepcopy(parents)
        wrong_parent[1]["input"]["request"]["destination"]+=1
        with self.assertRaises(ValueError):
            verify_case(case,snap,scored,wrong_parent)


if __name__=="__main__":
    unittest.main()
