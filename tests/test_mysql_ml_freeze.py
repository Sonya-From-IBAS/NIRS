import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import train_mysql_ml as training


class FrozenModels(unittest.TestCase):
    def test_existing_registry_is_verified_and_never_retrained_on_resume(self):
        trial = {"view": "structure", "params": {"C": 1.0}}
        selection = {model: trial for model in training.MODELS}
        registered = {name: {**trial, "artifact_id": "id_" + name} for name in selection}
        manifest = {"cv_fingerprint": "run-one", "models": registered}
        with tempfile.TemporaryDirectory() as temp, patch.object(training, "fit_on_train") as fit:
            folder = Path(temp)
            (folder / "models.json").write_text(json.dumps(manifest), encoding="utf-8")
            store = Mock()
            cv = {"fingerprint": "run-one", "best_by_model": selection}
            self.assertEqual(training.freeze_models(store, None, cv, folder, 1), manifest)
            self.assertEqual(store.get_artifact.call_count, 3)
            with self.assertRaisesRegex(ValueError, "different training run"):
                training.freeze_models(store, None, {**cv, "fingerprint": "other"}, folder, 1)
            different = dict(selection, logistic={**trial, "view": "structure_tfidf"})
            with self.assertRaisesRegex(ValueError, "selection differs"):
                training.freeze_models(store, None, {**cv, "best_by_model": different}, folder, 1)
            fit.assert_not_called()


if __name__ == "__main__":
    unittest.main()
