import sys
import unittest
from copy import deepcopy
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mysql_diagnostic_model_input import diagnostic_contracts, diagnostic_features, diagnostic_matrices, open_probes
from mysql_reference_features import REFERENCE_FEATURE_NAMES
from mysql_study_model_input import fit_study_encoder, study_matrices
from mysql_study_training_features import BASE_FEATURE_NAMES, study_contract_key
from train_mysql_policy_repair import portable_record


class DiagnosticModelInputTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = diagnostic_contracts()
        cls.probes = open_probes(cls.catalog)

    def test_all_registered_forms_carry_one_trusted_effect(self):
        represented = set()
        for sample in self.probes:
            row = sample["input"]
            key = study_contract_key(row)
            represented.add((key, row["template"]))
            facts = diagnostic_features(row, self.catalog[key])
            self.assertEqual(set(facts), set(REFERENCE_FEATURE_NAMES))
            self.assertEqual(sum(facts[k] for k in REFERENCE_FEATURE_NAMES[:2]), 1)
            self.assertEqual(sum(facts[k] for k in REFERENCE_FEATURE_NAMES[2:]), 0)
        expected = {(key, template) for key, route in self.catalog.items() for template in route.templates}
        self.assertEqual(represented, expected)
        self.assertEqual(len({key for key, template in represented}), 14)

    def test_unsupported_effect_or_nonmatching_binding_is_unknown(self):
        row = self.probes[0]["input"]
        route = self.catalog[study_contract_key(row)]
        for bad in (dict(operation_version=True), dict(handler={"effect":"self_reported"}),
                    dict(values=[True, 87]), dict(parameter_origin="reconstructed"),
                    dict(sql=row["sql"]+" "), dict(request={})):
            self.assertFalse(any(diagnostic_features(dict(row, **bad), route).values()))

    def test_a_review_card_or_completed_ui_log_cannot_assert_handler_ingress_or_policy(self):
        row = next(p["input"] for p in self.probes if p["input"]["operation"]=="release_supplier_turnover")
        route = self.catalog[study_contract_key(row)]
        facts = diagnostic_features(row, route)
        self.assertEqual(facts["reference.effect_report"], 1)
        variant = deepcopy(row)
        variant["presentation"]["after"] = {"revision_no":87, "value":11}
        variant["service_log"] = None
        variant["dossier"]["allowed"] = False
        variant["reference_evidence"] = {"verdict":"forbidden", "presented":{}}
        self.assertEqual(facts, diagnostic_features(variant, route))
        for k in REFERENCE_FEATURE_NAMES[2:]:
            self.assertEqual(facts[k], 0)

    def test_ordinary_policy_relationships_still_use_observable_fields(self):
        row = next(p["input"] for p in self.probes if p["input"]["operation"]=="review_scoped_duty_assignment")
        features = portable_record({"input":row})["features"]["context"]
        self.assertGreater(features.get("evidence.agreements", 0), 0)
        self.assertGreater(features.get("evidence.uncompared_clauses", 0), 0)

    def test_matrix_prefix_is_frozen_and_metadata_does_not_change_predictions_input(self):
        # Use invented open inputs only to exercise matrix layout.
        rows = [p["input"] for p in self.probes]
        encoder = fit_study_encoder(rows[:5], with_text=False)
        legacy = study_matrices(rows, {}, encoder)
        current = diagnostic_matrices(rows, self.catalog, encoder)
        nbase = len(BASE_FEATURE_NAMES)
        self.assertEqual((legacy.without_journal[:, :-nbase] != current.without_journal[:, :-nbase]).nnz, 0)
        self.assertEqual(current.with_journal.shape, legacy.with_journal.shape)
        decorated = [{"input":r, "reference":{"supported_tags":["bogus"]}, "target":"bogus"} for r in rows]
        self.assertEqual((current.with_journal != diagnostic_matrices(decorated, self.catalog, encoder).with_journal).nnz, 0)
        self.assertEqual(diagnostic_matrices([], self.catalog, encoder).with_journal.shape[0], 0)


if __name__ == "__main__":
    unittest.main()
