from pathlib import Path
import sys
import tempfile
import unittest

import joblib
import numpy as np
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import mysql_ml_pipeline as ml


class SQLPipelineTests(unittest.TestCase):
    def setUp(self):
        self.sql = ["SELECT a FROM books", "SELECT a,b FROM books",
                    "SELECT COUNT(*) FROM books", "SELECT COUNT(b) FROM books"]
        self.rows = [ml.sql_input(sql) for sql in self.sql]
        self.y = ["direct", "direct", "aggregate", "aggregate"]

    def test_masking_retains_token_operators_and_uses_training_vocabulary(self):
        encoder = ml.make_preprocessor("structure_tfidf")
        encoder.fit(self.rows)
        dictionary = encoder.transformer_list[1][1].named_steps["tfidf"].vocabulary_.copy()
        self.assertIn("(", dictionary)
        self.assertIn("COUNT (", dictionary)
        self.assertNotIn("books", dictionary)
        renamed = ml.sql_input("SELECT title FROM shelves")
        z = encoder.transform([self.rows[0], renamed])
        self.assertTrue(sparse.issparse(z))
        np.testing.assert_array_equal(z[0].toarray(), z[1].toarray())
        encoder.transform([ml.sql_input("SELECT SUM(price) FROM costs GROUP BY rank_code")])
        self.assertEqual(dictionary, encoder.transformer_list[1][1].named_steps["tfidf"].vocabulary_)
        self.assertNotIn("GROUP BY", dictionary)

    def test_missing_ast_imputed_with_training_median_and_unseen_category_ignored(self):
        encoder = ml.make_preprocessor("structure").fit(self.rows)
        keys = encoder.named_steps["encode"].vocabulary_
        width = keys["projection_width"]
        median = encoder.named_steps["impute"].statistics_[width]
        self.assertEqual(median, np.median([r["features"]["projection_width"] for r in self.rows]))
        unseen = ml.sql_input("SHOW TABLES")
        self.assertIsNone(unseen["features"]["projection_width"])
        z = encoder.transform([unseen])
        self.assertTrue(np.isfinite(z.data).all())
        self.assertAlmostEqual(z[0, width], median / encoder.named_steps["scale"].scale_[width])
        self.assertNotIn("command=SHOW", keys)
        self.assertTrue(np.isfinite(ml.make_preprocessor("structure").fit_transform([unseen]).data).all())

    def test_provenance_fields_cannot_enter_the_feature_vector(self):
        self.assertEqual(len(self.rows[0]["features"]), 63)
        self.assertNotIn("qa_parse_status", self.rows[0]["features"])
        self.rows[0]["features"]["group_id"] = "group-one"
        with self.assertRaisesRegex(ValueError, "schema"):
            ml.make_preprocessor("structure").fit(self.rows)

    def test_format_ablation_removes_markers_and_preserves_statements(self):
        a = ml.sql_input("SELECT a FROM books")
        b = ml.sql_input("SELECT /* note */ a FROM books")
        encoder = ml.make_preprocessor("structure_tfidf", exclude_format=True)
        z = encoder.fit_transform([a, b])
        np.testing.assert_array_equal(z[0].toarray(), z[1].toarray())
        structure, text = [part for _, part in encoder.transformer_list]
        self.assertFalse(ml.FORMAT_FEATURES.intersection(structure.named_steps["encode"].vocabulary_))
        self.assertNotIn("COMMENT", text.named_steps["tfidf"].vocabulary_)
        masked = text.named_steps["mask"].transform([ml.sql_input("SELECT /*! DISTINCT */ a FROM books")])[0]
        self.assertIn("DISTINCT", masked.split())
        self.assertNotIn("EXEC_COMMENT", masked.split())

    def test_independent_estimator_components_serialize_as_one_sql_pipeline(self):
        pre = ml.make_preprocessor("structure_tfidf")
        matrix = pre.fit_transform(self.rows)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "model.joblib"
            for name in ml.MODELS:
                params = {"class_weight": "balanced"}
                params.update({"min_samples_leaf": 1, "max_depth": 12} if name == "random_forest" else {"C": 1.0})
                clf = ml.make_classifier(name, params, seed=42, jobs=1).fit(matrix, self.y)
                pipe = ml.fitted_pipeline(pre, clf)
                joblib.dump(pipe, path)
                loaded = joblib.load(path)
                self.assertEqual(ml.predict_sql(loaded, self.sql[0]), clf.predict(matrix[:1])[0])
                np.testing.assert_array_equal(loaded.predict(self.rows), clf.predict(matrix))


if __name__ == "__main__":
    unittest.main()
