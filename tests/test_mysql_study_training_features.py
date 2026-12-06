import copy
import gzip
import json
import sys
import unittest
if __package__:
    from .archived_release import historical_snapshot
else:
    from archived_release import historical_snapshot
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from mysql_study_training_features import (BASE_FEATURE_NAMES, JOURNAL_FEATURE_NAMES, resolved_fact,
                                          study_contract_key, study_features, training_contracts)


@historical_snapshot("corpus")
class StudyTrainingFeatures(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        source = ROOT / "data/scenarios/mysql_corpus_v1/train/observations.jsonl.gz"
        cls.catalog = training_contracts()
        cls.examples = {}
        with gzip.open(source, "rt", encoding="utf-8") as stream:
            for row in map(json.loads, stream):
                raw = row["input"]
                contract = cls.catalog[study_contract_key(raw)]
                if "resolved_dossier" in raw and row["reference"]["supported_class"] == "legit":
                    cls.examples.setdefault(contract["rule"], raw)
                elif raw["operation"] == "issue_card_view":
                    cls.examples.setdefault("card", raw)
                if len(cls.examples) == 5:
                    break

    def contract(self, raw):
        return self.catalog[study_contract_key(raw)]

    def journal(self, raw):
        raw = copy.deepcopy(raw)
        contract = self.contract(raw)
        name, value = contract["fact_field"], resolved_fact(raw,contract)
        object_id = (raw["resolved_dossier"]["dossier_no"] if "resolved_dossier" in raw else raw["resolved_card"]["card_no"])
        rid = "example-journal-id"
        trace = {"request_id": rid, "decision_seq": 40}
        for key, source, seq in (("intake", "ticket_service", 10), ("receipt", "review_log", 20),
                                 ("presented", "handler_ingress", 30)):
            trace[key] = dict(source=source, seq=seq, complete=True, request_id=rid,
                              object_ref=object_id, visible={name:value})
        raw.update(request_id=rid, reference_evidence=trace)
        return raw

    def test_base_policy_agrees_for_all_families_independent_of_journal(self):
        coverage = {}
        path = ROOT / "data/scenarios/mysql_corpus_v1/train/observations.jsonl.gz"
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            for row in map(json.loads, stream):
                raw = row["input"]
                features = study_features(raw, self.contract(raw))
                allowed = row["reference"]["supported_class"] == "legit"
                self.assertEqual(features[BASE_FEATURE_NAMES[2]], 1)
                self.assertEqual(features[BASE_FEATURE_NAMES[3]], int(not allowed))
                self.assertEqual(sum(features[n] for n in JOURNAL_FEATURE_NAMES), 0)
                coverage[row["family"]] = coverage.get(row["family"],0) + 1
        self.assertEqual((len(coverage),sum(coverage.values())),(23,4200))

    def test_incomplete_or_foreign_stage_does_not_change_common_facts(self):
        for name in ("membership","card"):
            raw = self.journal(self.examples[name])
            contract = self.contract(raw)
            trace = raw["reference_evidence"]
            trace["presented"]["visible"] = {}
            trace["receipt"]["visible"] = {}
            complete = study_features(raw,contract)
            self.assertEqual([complete[n] for n in JOURNAL_FEATURE_NAMES], [1,1,0,1,1,0])
            trace["receipt"]["request_id"] += "-foreign"
            partial = study_features(raw,contract)
            self.assertEqual([partial[n] for n in JOURNAL_FEATURE_NAMES], [1,1,0,0,0,0])
            self.assertEqual([complete[n] for n in BASE_FEATURE_NAMES],[partial[n] for n in BASE_FEATURE_NAMES])
            trace["presented"]["seq"] = trace["decision_seq"]
            late = study_features(raw,contract)
            self.assertEqual(sum(late[n] for n in JOURNAL_FEATURE_NAMES),0)
            self.assertEqual([late[n] for n in BASE_FEATURE_NAMES],[complete[n] for n in BASE_FEATURE_NAMES])

    def test_late_change_and_unrelated_snapshots(self):
        raw = self.journal(self.examples["interval"])
        contract = self.contract(raw)
        trace = raw["reference_evidence"]
        field = contract["fact_field"]
        trace["presented"]["visible"][field] += 1
        features = study_features(raw,contract)
        self.assertEqual([features[n] for n in JOURNAL_FEATURE_NAMES], [1,0,1,1,0,1])
        trace["presented"]["object_ref"] += 1
        self.assertEqual(sum(study_features(raw,contract)[n] for n in JOURNAL_FEATURE_NAMES),0)
        raw["request_id"] += "-foreign"
        self.assertEqual(sum(study_features(raw,contract)[n] for n in JOURNAL_FEATURE_NAMES),0)

    def test_missing_policy_is_not_permission_and_gold_is_never_an_input(self):
        raw = self.journal(self.examples["signoff"])
        contract = self.contract(raw)
        del raw["policy"]["signoff"]["version"]
        features = study_features(raw,contract)
        self.assertEqual([features[n] for n in BASE_FEATURE_NAMES[2:]], [0,0])
        self.assertEqual(features[JOURNAL_FEATURE_NAMES[0]], 1)
        raw.update(target="arbitrary", family="unrelated", assignment="hidden")
        self.assertEqual(study_features(raw,contract),features)

    def test_namespace_bindings_and_directory_identity_precede_feature_extraction(self):
        raw = self.journal(self.examples["membership"])
        contract = self.contract(raw)
        for mutate in ("operation_version","application","template","policy_lookup","directory","parameter_type"):
            with self.subTest(mutate=mutate):
                altered = copy.deepcopy(raw)
                if mutate == "operation_version":
                    altered["operation_version"] = True
                elif mutate == "application":
                    altered["application"] = "foreign"
                elif mutate == "template":
                    altered["template"] += " "
                elif mutate == "policy_lookup":
                    altered["request"]["principal"] += 10000000
                elif mutate == "directory":
                    altered["resolved_dossier"][contract["fact_field"]] += 1
                else:
                    altered["parameter_contract"][0]["type"] = "TEXT"
                self.assertEqual(sum(study_features(altered,contract).values()),0)


if __name__ == "__main__":
    unittest.main()
