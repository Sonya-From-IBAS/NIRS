import csv
import gzip
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import evaluate_mysql_regex as study


def decision(label="legit", *hits):
    return SimpleNamespace(label=label, matched=bool(hits), rule_id=hits[0] if hits else None,
                           all_hits=hits, reason="test")


class RegexProtocol(unittest.TestCase):
    def test_train_reader_requests_only_train(self):
        store = MagicMock()
        conn = store.connect.return_value.__enter__.return_value
        with patch.object(study, "_check_release") as check, patch.object(study, "_aligned_partition") as read:
            self.assertIs(study.load_train(store), read.return_value)
        check.assert_called_once_with(conn)
        read.assert_called_once_with(conn, "train")

    def test_missing_freeze_stops_before_opening_db(self):
        with tempfile.TemporaryDirectory() as name, patch.object(study, "ROOT", Path(name)), \
                patch.object(study, "load_development") as read:
            with self.assertRaises(FileNotFoundError):
                study.evaluate(None, Path(name))
            read.assert_not_called()

    def test_commit_and_working_tree_must_both_match(self):
        with tempfile.TemporaryDirectory() as name, patch.object(study, "ROOT", Path(name)):
            folder = Path(name)
            source = folder / "test.py"
            source.write_bytes(b"# original\r\n")
            signature = {"source_sha256_lf": {"test.py": study.source_hash(source.read_bytes())}}
            manifest = {"signature": signature}
            receipt = folder / "freeze.json"
            receipt.write_bytes(study.json_bytes(manifest))
            study.git("init", "--quiet")
            study.git("add", "freeze.json", "test.py")
            with patch.object(study, "rule_signature", return_value=signature):
                with self.assertRaises(ValueError):
                    study.committed_freeze(folder)
                study.git("-c", "user.name=RegexTest", "-c", "user.email=regex@example.invalid",
                          "-c", "commit.gpgsign=false", "commit", "-qm", "Train freeze")
                saved, sha = study.committed_freeze(folder)
                self.assertEqual(saved, manifest)
                self.assertEqual(len(sha), 40)
                receipt.write_bytes(study.json_bytes({**manifest, "train": "changed"}))
                with self.assertRaisesRegex(ValueError, "Commit the train freeze"):
                    study.committed_freeze(folder)
                receipt.write_bytes(study.json_bytes(manifest))
            with patch.object(study, "rule_signature", return_value={"source_sha256_lf": {}}):
                with self.assertRaisesRegex(ValueError, "live rules"):
                    study.committed_freeze(folder)

    def test_conflicts_no_match_and_zero_hit_rules_are_auditable(self):
        rules = {"obfuscated.test": "A", "sqli.test": "B", "privilege.empty": "C"}
        items = [decision("obfuscated", "obfuscated.test", "sqli.test"), decision(), decision()]
        scores = study.score_rules(["sqli", "obfuscated", "legit"], items, rules)
        self.assertEqual(scores["cross_class_conflicts"], 1)
        self.assertEqual(scores["fallback_by_target"], {"obfuscated": 1, "legit": 1})
        self.assertEqual(scores["rules"]["sqli.test"]["hit_precision"], 1)
        self.assertEqual(scores["rules"]["sqli.test"]["selected"], 0)
        self.assertIsNone(scores["rules"]["privilege.empty"]["hit_precision"])
        with self.assertRaisesRegex(ValueError, "trace"):
            study.score_rules(["legit"], [decision("sqli", "sqli.unknown")], rules)

    def test_examples_prefer_same_group_and_same_command_over_distant_twin(self):
        labels = [{"sql_sha256": str(i), "group_id": group, "target_class": target}
                  for i, (group, target) in enumerate([("a", "sqli"), ("b", "sqli"), ("c", "legit"),
                                                      ("b", "legit"), ("b", "legit")])]
        def features(command, value):
            return {"features": {"command": command, **dict.fromkeys(study.WITNESS_FEATURES, value)}}
        part = SimpleNamespace(split="train", labels=labels, inputs=[features("SELECT", 0), features("SELECT", 0),
                               features("SELECT", 0), features("UPDATE", 0), features("SELECT", 1)])
        decisions = [decision("sqli", "sqli.case", "sqli.secondary")] * 2 + [decision()] * 3
        rules = ("sqli.case", "sqli.secondary", "privilege.empty")
        pairs = study.training_examples(part, decisions, rules)["rules"]
        self.assertEqual(pairs["sqli.case"]["positive_sql_sha256"], "1")
        self.assertEqual(pairs["sqli.case"]["control_sql_sha256"], "4")
        self.assertTrue(pairs["sqli.case"]["same_group"])
        self.assertTrue(pairs["sqli.case"]["same_command"])
        self.assertEqual(pairs["sqli.secondary"]["status"], "paired")
        self.assertFalse(pairs["sqli.secondary"]["selected_on_positive"])
        self.assertEqual(pairs["privilege.empty"]["status"], "no_correct_hit")
        part.split = "validation"
        with self.assertRaisesRegex(ValueError, "train"):
            study.training_examples(part, decisions, rules)

    def test_pairs_by_identity_and_explicit_hits(self):
        labels = [{"sql_sha256": str(i), "group_id": "g", "target_basis": "x", "target_class": label}
                  for i, label in enumerate(["sqli", "legit", "privilege"])]
        part = SimpleNamespace(split="validation", labels=labels)
        regex = [decision("sqli", "sqli.test"), decision(), decision("sqli", "sqli.test")]
        ml_values = ["legit", "sqli", "privilege"]
        rows = [dict(split=part.split, **row, **dict.fromkeys(study.NAMES, pred))
                for row, pred in zip(labels, ml_values)]
        with tempfile.TemporaryDirectory() as name:
            path = Path(name) / "ml.csv.gz"
            def save(items):
                with gzip.open(path, "wt", encoding="utf-8", newline="") as out:
                    writer = csv.DictWriter(out, fieldnames=rows[0].keys())
                    writer.writeheader()
                    writer.writerows(items)
            save(reversed(rows))
            paired = study.paired_results(part, regex, study.read_ml([part], path))
            for name in study.NAMES:
                self.assertEqual(paired[name]["regex_only_correct"], 2)
                self.assertEqual(paired[name]["matched_fixes"], 1)
                self.assertEqual(paired[name]["ml_only_correct"], 1)
                self.assertEqual(paired[name]["matched_regressions"], 1)
                self.assertEqual(paired[name]["overrides_by_rule"]["sqli.test"],
                                 {"selected": 2, "fixes": 1, "regressions": 1})
            for bad in ([*rows, rows[0]], rows[:1], [{**rows[0], "group_id": "wrong"}, *rows[1:]],
                        [{**rows[0], "target_class": "legit"}, *rows[1:]]):
                save(bad)
                with self.assertRaises(ValueError):
                    study.read_ml([part], path)


if __name__ == "__main__":
    unittest.main()
