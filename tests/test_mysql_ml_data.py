from hashlib import sha256
from pathlib import Path
import sys
import unittest
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import mysql_ml_data as ml


class MLDevelopmentDataTests(unittest.TestCase):
    def example(self, number):
        sql = f"SELECT {number}"
        key = sha256(sql.encode()).hexdigest()
        features = ml.extract_features(sql)
        features.pop("qa_parse_status")
        input_row = {"sql_sha256": key, "sql_text": sql, "features": features}
        label = {"sql_sha256": key, "group_id": str(number), "target_class": "legit",
                 "target_basis": "obfuscation_unreviewed"}
        return input_row, label

    def test_alignment_uses_hash_and_does_not_expose_labels(self):
        a, b = self.example(1), self.example(2)
        conn = MagicMock()
        conn.execute.return_value = [b[1], a[1]]
        with patch.dict(ml.DEVELOPMENT_ROWS, train=2), patch.object(ml, "read_model_inputs", return_value=[a[0], b[0]]):
            batch = ml._aligned_partition(conn, "train")
        self.assertEqual(batch.labels, [a[1], b[1]])
        self.assertEqual(set(batch.inputs[0]), {"sql_text", "features"})

    def test_only_reviewed_ambiguity_can_be_excluded(self):
        a, b = self.example(1), self.example(2)
        conn = MagicMock()
        missing = {**b[1], "target_class": None}
        with patch.dict(ml.DEVELOPMENT_ROWS, train=2), patch.object(ml, "read_model_inputs", return_value=[a[0], b[0]]):
            conn.execute.return_value = [a[1], {**missing, "target_basis": "obfuscation_ambiguous"}]
            batch = ml._aligned_partition(conn, "train")
            self.assertEqual(batch.labels, [a[1]])
            self.assertEqual(batch.excluded_ambiguous, 1)
            conn.execute.return_value = [a[1], missing]
            with self.assertRaisesRegex(ValueError, "five-class target"):
                ml._aligned_partition(conn, "train")

    def test_rejects_missing_label_wrong_sql_or_extra_feature(self):
        row, label = self.example(3)
        for inputs, labels, reason in (([row], [], "missing label"),
                                       ([dict(row, sql_text="SELECT 0")], [label], "fingerprint"),
                                       ([dict(row, features={**row["features"], "source": "synthetic"})],
                                        [label], "schema")):
            conn = MagicMock()
            conn.execute.return_value = labels
            with self.subTest(reason=reason), patch.object(ml, "read_model_inputs", return_value=inputs):
                with self.assertRaisesRegex(ValueError, reason):
                    ml._aligned_partition(conn, "train")

    def test_holdouts_and_release_drift_blocked_before_read(self):
        conn = MagicMock()
        for split in ("diagnostic", "transfer"):
            with self.assertRaisesRegex(ValueError, "only train and validation"):
                ml._aligned_partition(conn, split)
        conn.execute.assert_not_called()
        store = MagicMock()
        store.connect.return_value.__enter__.return_value = conn
        conn.execute.return_value.fetchone.return_value = {"release_id": "obsolete"}
        with patch.object(ml, "read_model_inputs") as reader, self.assertRaisesRegex(ValueError, "pinned"):
            ml.load_development(store)
        reader.assert_not_called()
        self.assertIn("REPEATABLE READ, READ ONLY", conn.execute.call_args_list[0].args[0])

    def test_open_diagnostics_are_separate_from_fit_and_validation_groups(self):
        labels = [self.example(i)[1] for i in range(3)]
        train = ml.Partition("train", [], [labels[0]])
        validation = ml.Partition("validation", [], [labels[1]])
        store = MagicMock()
        conn = store.connect.return_value.__enter__.return_value
        public = ml.Partition("diagnostic", [], [labels[2]])
        with patch.object(ml, "_check_release"), patch.object(ml, "_read_partition", return_value=public) as reader:
            self.assertIs(ml.load_open_diagnostic(store, train, validation), public)
            reader.assert_called_once_with(conn, "diagnostic", 3210)
            for other in (train, validation):
                for key in ("group_id", "sql_sha256"):
                    reader.return_value = ml.Partition("diagnostic", [], [{**labels[2], key: other.labels[0][key]}])
                    with self.assertRaisesRegex(ValueError, key):
                        ml.load_open_diagnostic(store, train, validation)

    def test_detects_group_or_exact_sql_shared_by_train_and_validation(self):
        _, a = self.example(1)
        _, b = self.example(2)
        store = MagicMock()
        conn = store.connect.return_value.__enter__.return_value
        conn.execute.return_value.fetchone.return_value = {"release_id": ml.BALANCED_RELEASE,
                                                           "bundle_sha256": ml.BUNDLE_SHA256,
                                                           "feature_version": ml.FEATURE_VERSION}
        for key in ("group_id", "sql_sha256"):
            train = ml.Partition("train", [], [a])
            validation = ml.Partition("validation", [], [{**b, key: a[key]}])
            with self.subTest(key=key), patch.object(ml, "_aligned_partition", side_effect=[train, validation]):
                with self.assertRaisesRegex(ValueError, key):
                    ml.load_development(store)

    def test_equal_input_bounds_for_a_single_five_class_target(self):
        inputs = [{"sql_text": sql, "features": {"x": 1}}
                  for sql in ("SELECT 111", "SELECT 222", "SELECT 333", "SELECT COUNT(*)")]
        labels = [{"target_class": cls} for cls in ("obfuscated", "legit", "sqli", "sqli")]
        collisions = ml.representation_collisions(ml.Partition("train", inputs, labels))
        structure, both = collisions["structure"], collisions["structure_and_masked_text"]
        self.assertEqual(structure["minimum_errors"], 2)
        self.assertEqual(both["minimum_errors"], 2)
        self.assertEqual(both["mixed_rows_by_label_set"], {"legit / obfuscated / sqli": 3})
        self.assertEqual(both["labeled_rows"], 4)
        with self.assertRaisesRegex(ValueError, "only use train"):
            ml.representation_collisions(ml.Partition("validation", inputs, labels))

    def test_grouped_folds_are_repeatable_and_cover_all_five_classes(self):
        labels = []
        for group in range(9):
            for target in ("sqli", "privilege", "exfiltration", "obfuscated", "legit"):
                labels.append({"target_class": target, "group_id": str(group)})
        train = ml.Partition("train", [], labels)
        folds = [list(held) for _, held in ml.training_folds(train)]
        self.assertEqual(folds, [list(held) for _, held in ml.training_folds(train)])
        self.assertEqual(sorted(i for held in folds for i in held), list(range(len(labels))))
        for held in folds:
            self.assertEqual(len({labels[i]["group_id"] for i in held}) * 5, len(held))
        with self.assertRaisesRegex(ValueError, "only be built from train"):
            ml.training_folds(ml.Partition("validation", [], labels))
        with self.assertRaisesRegex(ValueError, "lacks required"):
            ml.training_folds(ml.Partition("train", [], [r for r in labels if r["target_class"] != "obfuscated"]))


if __name__ == "__main__":
    unittest.main()
