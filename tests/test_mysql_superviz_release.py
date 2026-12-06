import csv
import gzip
import hashlib
import json
import sys
import unittest
if __package__:
    from .archived_release import historical_snapshot
else:
    from archived_release import historical_snapshot
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from data_audit import lexical_template
from plan_mysql_family_splits import split_shape


RELEASE = ROOT / "results/mysql_superviz_split"
HISTORY = ROOT / "results/mysql_admission/members.csv.gz"
CONTEXT = ROOT / "data/scenarios/mysql_corpus_v1"
PUBLIC = "superviz26"
OLD_PACKAGES = {"text_dev", "text_400", "operations_1200"}
PARTS = ("train", "validation", "test")
CONTEXT_FIELDS = {"template": "template", "params": "values", "typed": "parameter_contract",
                  "request": "request", "policy": "policy", "actor": "actor_role",
                  "technical_permission": "technical_permission"}
EXPECTED_COUNTS = {
    "train": dict(legit=2800, sqli=700, privilege=700, exfiltration=700, obfuscated=700),
    "validation": dict(legit=450, sqli=0, privilege=150, exfiltration=150, obfuscated=150),
    "test": dict(legit=450, sqli=0, privilege=150, exfiltration=150, obfuscated=150),
}


def read_csv(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def read_context(part, table):
    with gzip.open(CONTEXT / part / (table + ".jsonl.gz"), "rt", encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class SupervizReleaseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.members = list(read_csv(RELEASE / "members.csv.gz"))
        cls.roles = list(read_csv(RELEASE / "source_roles.csv.gz"))
        cls.audit = json.loads((RELEASE / "audit.json").read_bytes())

    @historical_snapshot("corpus")
    def test_selected_ids_and_classes_preserve_contextual_release(self):
        members = {r["id"]: r for r in self.members}
        self.assertEqual(len(members), len(self.members))
        self.assertEqual(len(members), 7400)
        self.assertEqual(set(r["source"] for r in self.members), {"context", PUBLIC})
        context_ids = set()
        for part in PARTS:
            for record in read_context(part, "observations"):
                oid = record["id"]
                assigned = members[oid]
                self.assertEqual(assigned["source"], "context")
                self.assertEqual(assigned["role"], part)
                self.assertEqual(assigned["label"], record["reference"]["supported_class"])
                self.assertEqual(assigned["application"], record["input"]["application"])
                for flag, field in CONTEXT_FIELDS.items():
                    self.assertEqual(int(assigned[flag]), int(record["input"].get(field) is not None))
                context_ids.add(oid)
            for parent in read_context(part, "parents"):
                self.assertNotIn(parent["id"], members)
            counts = Counter(r["label"] for r in self.members if r["role"] == part)
            self.assertEqual(counts, Counter(EXPECTED_COUNTS[part]))
        self.assertEqual(len(context_ids), 6000)
        self.assertEqual(context_ids, {r["id"] for r in self.members if r["source"] == "context"})
        self.assertEqual(self.audit["counts"], EXPECTED_COUNTS)
        self.assertEqual(hashlib.sha256((RELEASE / "members.csv.gz").read_bytes()).hexdigest(),
                         self.audit["membership_artifact"])

    def test_source_dispositions_are_exhaustive_and_traceable(self):
        roles = {r["id"]: r for r in self.roles}
        self.assertEqual(len(roles), len(self.roles))
        self.assertEqual(len(roles), 51244 + 2080)
        selected = {r["id"]: r for r in self.members if r["source"] == PUBLIC}
        self.assertEqual({r["id"] for r in self.roles if r["assigned_role"] == "train"}, set(selected))
        self.assertEqual(Counter(r["assigned_role"] for r in self.roles), Counter({
            "train": 1400, "authored_regression": 2080, "unselected_reservoir": 23679,
            "unselected_train_pool": 6910, "historical_calibration": 5550,
            "open_adventureworks": 4960, "open_ohr": 8745,
        }))
        checked = set()
        old_ids = set()
        for original in read_csv(HISTORY):
            if original["source"] not in OLD_PACKAGES | {PUBLIC}:
                continue
            row = roles[original["id"]]
            checked.add(row["id"])
            for field in ("application", "operation", "campaign", "source", "previous_role", "sql_sha", "label"):
                self.assertEqual(row[field], original[field])
            if row["source"] in OLD_PACKAGES:
                self.assertEqual(row["assigned_role"], "authored_regression")
                old_ids.add(row["id"])
            if row["assigned_role"] == "train":
                self.assertEqual(row["source"], PUBLIC)
                self.assertEqual(row["previous_role"], "train")
                self.assertIn(row["application"], {"sakila", "OurAirports"})
                member = selected[row["id"]]
                self.assertEqual(member["source_version"], original["version"])
                self.assertEqual(member["role"], row["assigned_role"])
                for field in ("application", "source", "label"):
                    self.assertEqual(member[field], row[field])
        self.assertEqual(checked, set(roles))
        self.assertEqual(len(old_ids), 2080)
        self.assertTrue(old_ids.isdisjoint(r["id"] for r in self.members))

    def test_public_training_controls_match_operation_mix(self):
        selected = [r for r in self.roles if r["assigned_role"] == "train"]
        self.assertEqual(len({r["sql_sha"] for r in selected}), 1400)
        for app in ("OurAirports", "sakila"):
            distribution = defaultdict(Counter)
            for r in selected:
                if r["application"] == app:
                    distribution[r["label"]][r["operation"]] += 1
            self.assertEqual(distribution["legit"], distribution["sqli"])
            self.assertEqual(sum(distribution["legit"].values()), 350)
            pool = defaultdict(set)
            for r in self.roles:
                if r["source"] == PUBLIC and r["application"] == app and r["previous_role"] == "train":
                    pool[r["label"]].add(r["operation"])
            self.assertEqual(set(distribution["legit"]), pool["legit"] & pool["sqli"])

    @historical_snapshot("corpus")
    def test_raw_normalized_and_structural_inputs_do_not_cross_partitions(self):
        keys = {part: defaultdict(set) for part in PARTS}
        selected_ids = {r["id"] for r in self.members if r["source"] == PUBLIC}
        public_sql_hashes = set()
        public_shapes = set()
        for r in read_csv(HISTORY):
            if r["id"] in selected_ids:
                for kind in ("sha", "lex", "shape"):
                    keys["train"][kind].update((r["sql_" + kind], r["template_" + kind]))
                public_sql_hashes.update((r["sql_sha"], r["template_sha"]))
                public_shapes.update((r["sql_shape"], r["template_shape"]))
        reserved = list(read_csv(ROOT / "results/mysql_admission/independent/candidate_ids.csv"))
        self.assertTrue(public_sql_hashes.isdisjoint(r["sql_sha"] for r in reserved))
        passports = json.loads((CONTEXT.parent / "mysql_pilot/passports.json").read_bytes())
        reserved_shapes = {
            split_shape(text)
            for p in passports if p["reservation"] in {"main_test_reserved", "diagnostic_reserved"}
            for text in (p["base_template"], p["base_template"].replace("?", "1"))
        }
        self.assertTrue(reserved_shapes)
        self.assertTrue(public_shapes.isdisjoint(reserved_shapes))
        for part in PARTS:
            unique_texts = set()
            for table in ("observations", "parents"):
                for r in read_context(part, table):
                    unique_texts.update((r["input"]["sql"], r["input"]["template"]))
            for text in unique_texts:
                keys[part]["sha"].add(digest(text))
                keys[part]["lex"].add(digest(lexical_template(text)))
                keys[part]["shape"].add(split_shape(text))
            for member in self.members:
                if member["role"] == part:
                    for field in ("id", "application", "component"):
                        keys[part][field].add(member[field])
        for left, right in combinations(PARTS, 2):
            for field in ("sha", "lex", "shape", "id", "application", "component"):
                self.assertTrue(keys[left][field].isdisjoint(keys[right][field]), (left, right, field))
        self.assertTrue(all(not any(v.values()) for v in self.audit["cross_role_intersections"].values()))


if __name__ == "__main__":
    unittest.main()
