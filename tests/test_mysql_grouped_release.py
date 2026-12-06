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


OUT = ROOT / "results/mysql_grouped_split"
HISTORY = ROOT / "results/mysql_admission"
PREVIOUS = ROOT / "results/mysql_superviz_split"
CONTEXT = ROOT / "data/scenarios/mysql_corpus_v1"
PUBLIC = "superviz26"
QUOTAS = {"train": 700, "validation": 150, "test": 150}
HASHES = ("sha", "lex", "shape")


def csv_rows(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def context_rows(role, table):
    with gzip.open(CONTEXT / role / f"{table}.jsonl.gz", "rt", encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class GroupedReleaseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.members = list(csv_rows(OUT / "members.csv.gz"))
        cls.by_id = {r["id"]: r for r in cls.members}
        cls.public = {r["id"]: r for r in cls.members if r["source"] == PUBLIC}
        details = list(csv_rows(OUT / "superviz_members.csv.gz"))
        cls.details = {r["id"]: r for r in details}
        if len(cls.details) != len(details):
            raise ValueError("Duplicate public source manifest ID")
        cls.ledger = list(csv_rows(HISTORY / "members.csv.gz"))
        anchors = {r["anchor_id"] for r in details}
        cls.history = {r["id"]: r for r in cls.ledger if r["id"] in anchors}
        cls.audit = json.loads((OUT / "audit.json").read_bytes())

    @historical_snapshot("corpus")
    def test_published_counts_and_contextual_lineage(self):
        self.assertEqual(len(self.members), len(self.by_id))
        self.assertEqual(len(self.members), 8000)
        self.assertEqual(set(self.public), set(self.details))
        self.assertEqual(len(self.public), len(self.history))
        self.assertEqual({row["source"] for row in self.members}, {PUBLIC, "context"})
        self.assertEqual(hashlib.sha256((OUT / "members.csv.gz").read_bytes()).hexdigest(),
                         self.audit["membership_artifact"])
        context_ids, pair_roles, input_ids = set(), {}, {}
        for part, n in QUOTAS.items():
            obs = Counter(row["label"] for row in self.members if row["role"] == part)
            expected = dict(legit=4*n, sqli=n, privilege=n, exfiltration=n, obfuscated=n)
            self.assertEqual(obs, expected)
            self.assertEqual(self.audit["counts"][part], expected)
            for table in ("observations", "parents"):
                for record in context_rows(part, table):
                    oid, pair = record["id"], record["pair"]
                    self.assertEqual(pair_roles.setdefault(pair, part), part)
                    for related in (oid, record["reference"].get("parent_id")):
                        if related:
                            self.assertEqual(input_ids.setdefault(related, part), part)
                    if table == "parents":
                        self.assertNotIn(oid, self.by_id)
                        continue
                    member = self.by_id[oid]
                    self.assertEqual((member["source"], member["role"], member["application"], member["label"]),
                                     ("context", part, record["input"]["application"], record["reference"]["supported_class"]))
                    context_ids.add(oid)
        self.assertEqual(len(context_ids), 6000)
        self.assertEqual(context_ids, set(self.by_id) - set(self.public))

    def test_superviz_operation_balance_and_historical_open_controls(self):
        matched = {part: defaultdict(Counter) for part in QUOTAS}
        self.assertEqual(len({r["sql_sha"] for r in self.details.values()}), len(self.public))
        open_ids = {r["id"] for r in csv_rows(PREVIOUS / "historical_replays.csv.gz")}
        self.assertTrue(open_ids.isdisjoint(self.public))
        old_ids = {r["id"] for r in self.ledger}
        old_fingerprints = {r[f] for r in self.ledger for f in ("sql_sha", "template_sha")}
        source_coords = set()
        forms, operation_parts, campaign_parts = defaultdict(set), {}, defaultdict(set)
        for r in self.details.values():
            anchor=self.history[r["anchor_id"]]
            self.assertEqual(operation_parts.setdefault(anchor["operation"],r["role"]),r["role"])
            forms[anchor["operation"]].add((anchor["sql_lex"],anchor["sql_shape"]))
        for r in self.ledger:
            if r["source"]==PUBLIC and r["campaign"]:
                campaign_parts[r["application"],r["campaign"]].add(
                    "train" if r["previous_role"]=="train" else operation_parts.get(r["operation"]))
        for oid, source in self.details.items():
            row = self.public[oid]
            anchor = self.history[source["anchor_id"]]
            self.assertEqual(row["source_version"], source["version"])
            self.assertEqual((source["source"], row["application"], row["label"]),
                             (PUBLIC, source["application"], source["label"]))
            for name in ("application","operation","label","template_sha","template_lex","template_shape"):
                self.assertEqual(source[name], anchor[name], (oid, name))
            self.assertIn((source["sql_lex"],source["sql_shape"]), forms[source["operation"]])
            if oid == anchor["id"]:
                for name in ("version","previous_role","campaign","sql_sha","sql_lex","sql_shape","evaluated_in_db"):
                    self.assertEqual(source[name], anchor[name], (oid, name))
            else:
                self.assertIn(row["role"], ("validation","test"))
                self.assertEqual(source["previous_role"], "fresh_public_event")
                self.assertEqual(source["version"], "mysql-superviz-grouped-source-v1")
                self.assertNotIn(oid, old_ids)
                self.assertNotIn(source["sql_sha"], old_fingerprints)
                cd_member = {"sakila":"superviz26-cd/b.csv", "OurAirports":"superviz26-cd/a.csv"}[source["application"]]
                member = source["source_member"]
                self.assertIn(member, (cd_member, f"superviz26-full/{source['application']}.csv"))
                index = int(source["source_row"])
                self.assertGreaterEqual(index, 0)
                prefix = "sv26cd" if member == cd_member else "sv26"
                self.assertEqual(oid, f"{prefix}:{source['application']}:{index}")
                self.assertNotIn((member, index), source_coords)
                source_coords.add((member, index))
                if source["label"]=="sqli":
                    self.assertEqual(campaign_parts[source["application"],source["campaign"]],{row["role"]})
            self.assertEqual(source["status"], "logged_sql_control")
            self.assertEqual(source["evaluated_in_db"], "0")
            self.assertTrue(source["operation"])
            if source["label"] == "sqli":
                self.assertTrue(source["campaign"])
            matched[row["role"]][row["label"]][source["application"], source["operation"]] += 1
        for part, pools in matched.items():
            self.assertEqual(pools["legit"], pools["sqli"], part)
            self.assertEqual(sum(pools["sqli"].values()), QUOTAS[part])
        fresh=self.audit["fresh_source"]
        counts=Counter(r["label"] for r in self.details.values() if r["previous_role"]=="fresh_public_event")
        self.assertEqual(counts,fresh["matched"])
        self.assertEqual(fresh["historical_full_coordinates_verified"],{"OurAirports":13709,"sakila":12024})
        self.assertEqual(set(fresh["members"]),set(fresh["contradiction_check_rows"]))
        for name,counts_by_label in fresh["contradiction_check_rows"].items():
            self.assertEqual(sum(counts_by_label.values()),fresh["members"][name]["data_rows"])

    @historical_snapshot("corpus")
    def test_hashes_operations_campaigns_and_components_do_not_cross_roles(self):
        keys = {part: defaultdict(set) for part in QUOTAS}
        for row in self.members:
            self.assertTrue(row["component"])
            keys[row["role"]]["component"].add(row["component"])
            keys[row["role"]]["id"].add(row["id"])
        for oid, source in self.details.items():
            part = self.public[oid]["role"]
            for name in ("operation", "campaign"):
                if source[name]:
                    keys[part][name].add((source["application"], source[name]))
            for kind in HASHES:
                values = (source["sql_"+kind], source["template_"+kind])
                self.assertTrue(all(values))
                keys[part][kind].update(values)
        for part in QUOTAS:
            texts = {r["input"][field] for table in ("observations", "parents")
                     for r in context_rows(part, table) for field in ("sql", "template")}
            for text in texts:
                keys[part]["sha"].add(sha(text))
                keys[part]["lex"].add(sha(lexical_template(text)))
                keys[part]["shape"].add(split_shape(text))
        for a, b in combinations(QUOTAS, 2):
            for kind in (*HASHES, "operation", "campaign", "id", "component"):
                self.assertTrue(keys[a][kind].isdisjoint(keys[b][kind]), (a,b,kind))

    def test_diagnostic_reservations_are_kept_separate(self):
        candidates = list(csv_rows(HISTORY / "independent/candidate_ids.csv"))
        self.assertTrue(candidates)
        self.assertTrue({r["id"] for r in candidates}.isdisjoint(self.by_id))
        exact = {r[name] for r in self.details.values() for name in ("sql_sha", "template_sha")}
        self.assertTrue(exact.isdisjoint(r["sql_sha"] for r in candidates))
        pilot = CONTEXT.parent / "mysql_pilot"
        contracts = json.loads((pilot / "diagnostic_reservations.json").read_bytes())["applications"]
        self.assertTrue({c["application"] for c in contracts}.isdisjoint(r["application"] for r in self.members))
        passports = json.loads((pilot / "passports.json").read_bytes())
        reserved = {split_shape(form) for p in passports
                    if p["reservation"] in ("diagnostic_reserved", "main_test_reserved")
                    for form in (p["base_template"], p["base_template"].replace("?", "1"))}
        self.assertTrue(reserved)
        shapes = {r[field] for r in self.details.values() for field in ("sql_shape", "template_shape")}
        self.assertTrue(reserved.isdisjoint(shapes))

    def test_heldout_public_groups_are_disjoint_from_historical_training(self):
        historical = [r for r in self.ledger if r["source"] == PUBLIC and r["previous_role"] == "train"]
        self.assertEqual(len(historical), 8310)
        heldout = [r for r in self.details.values() if r["role"] != "train"]
        for field in ("operation", "campaign"):
            previous = {(r["application"],r[field]) for r in historical if r[field]}
            actual = {(r["application"],r[field]) for r in heldout if r[field]}
            self.assertTrue(previous.isdisjoint(actual), field)
        for kind in HASHES:
            names = ("sql_"+kind, "template_"+kind)
            previous = {r[field] for r in historical for field in names}
            actual = {r[field] for r in heldout for field in names}
            self.assertTrue(actual.isdisjoint(previous), kind)
        self.assertTrue({r["id"] for r in historical}.isdisjoint(r["id"] for r in heldout))


if __name__ == "__main__":
    unittest.main()
