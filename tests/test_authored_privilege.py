import hashlib
import json
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/authored_mysql/privilege"


class AuthoredPrivilegeRelease(unittest.TestCase):
    def test_exports_match_authored_text_and_group_membership(self):
        lineage = [json.loads(line) for line in (DATA / "lineage.jsonl").read_bytes().splitlines()]
        by_id = {r["record_id"]: r for r in lineage}
        self.assertEqual(len(lineage), 4000)
        self.assertEqual(len(by_id), 4000)
        groups = {}
        sources = {}
        seen = set()
        for split in ("train", "validation", "test"):
            for line in (DATA / f"{split}.jsonl").read_bytes().splitlines():
                row = json.loads(line)
                self.assertEqual(set(row), {"record_id", "sql", "sql_class"})
                rid, sql, label = row["record_id"], row["sql"], row["sql_class"]
                self.assertNotIn(rid, seen)
                seen.add(rid)
                self.assertEqual(hashlib.sha256(sql.encode()).hexdigest(), rid)
                info = by_id[rid]
                self.assertEqual(info["split"], split)
                filename = info["source_file"]
                if filename not in sources:
                    sources[filename] = (DATA / filename).read_text(encoding="utf-8-sig").splitlines()
                lines = sources[filename]
                i = info["source_line"] - 1
                if filename.endswith(".jsonl"):
                    authored = json.loads(lines[i])[label]
                else:
                    if label == "privilege":
                        i += 1
                        while not lines[i].strip():
                            i += 1
                    authored = lines[i]
                self.assertEqual(sql, authored)
                pair = groups.setdefault(info["pair_id"], [])
                pair.append((split, label))
        self.assertEqual(seen, set(by_id))
        self.assertEqual(len(groups), 2000)
        for pair in groups.values():
            self.assertEqual(len({s for s, _ in pair}), 1)
            self.assertCountEqual([label for _, label in pair], ["legit", "privilege"])

    def test_audit_identifies_the_delivered_pilot_and_release(self):
        report = json.loads((DATA / "audit.json").read_bytes())
        self.assertEqual(report["pilot"]["pairs"], 150)
        self.assertEqual(report["full"]["unique_concrete_actions"], 4000)
        self.assertEqual(report["full"]["cross_label_model_masks"], 0)
        for name, digest in report["full"]["files_sha256"].items():
            self.assertEqual(hashlib.sha256((DATA / name).read_bytes()).hexdigest(), digest)
