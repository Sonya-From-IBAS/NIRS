import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import mysql_diagnostic_publication as publication
import register_mysql_diagnostic_batch as registry
from audit_mysql_diagnostic_batch import compare_families
from check_mysql_study_validation_split import _record


def member(family, number, field, value, pair):
    template = f"SELECT probe.{field} FROM registry_{field} AS probe WHERE probe.{field} = ?"
    event = dict(id=f"{family}_{number}", group=family, input=dict(
        sql=template.replace("?", str(value)), template=template, dialect="mysql-8.4",
        application=f"app_{family}", operation=f"operation_{family}"))
    return _record(event, dict(family=family, pair=pair, level="easy"))


class BatchAdmissionTests(unittest.TestCase):
    def test_reserved_trios_share_one_source_and_group(self):
        allocation = publication.Allocation("study", "exfiltration", 6, additional_classes=("obfuscated",))
        events = [dict(id=f"{label}-{n}", target=label, group="held",
                       reference={"source": "study", "family": "O13"})
                  for label in ("legit", "exfiltration", "obfuscated") for n in range(6)]
        counts = publication._allocated_counts({"O13": allocation}, events)
        self.assertEqual(counts, {"legit": 6, "exfiltration": 6, "obfuscated": 6})
        for change in ({"target": "exfiltration"}, {"group": "other"}, {"id": events[0]["id"]},
                       {"reference": {"source": "other", "family": "O13"}}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                publication._allocated_counts({"O13": allocation}, events[:-1] + [dict(events[-1], **change)])

    def test_old_pair_allocation_keeps_its_two_reserved_classes(self):
        self.assertEqual(publication.Allocation("source", "privilege", 6).class_counts(),
                         {"legit": 6, "privilege": 6})
        with self.assertRaisesRegex(ValueError, "repeated class"):
            publication.Allocation("source", "exfiltration", 6, ("exfiltration",)).class_counts()

    def test_exact_sql_used_by_a_different_family_is_detected(self):
        first = member("E08", 1, "field_cc", 47, "cohort")
        second = member("P12", 1, "field_cc", 47, "permit")
        shared, _ = compare_families([first, second])
        self.assertEqual(shared["sha"], 2)  # Bound statement and its parameterized template.

    def test_structural_match_with_renamed_identifiers_and_other_values_is_detected(self):
        first = member("E08", 1, "field_cc", 47, "cohort")
        second = member("P12", 1, "field_mn", 98, "permit")
        shared, _ = compare_families([first, second])
        self.assertEqual(shared["sha"], 0)
        self.assertEqual(shared["lex"], 0)
        self.assertEqual(shared["shape"], 2)

    def test_identical_sql_is_allowed_only_for_the_two_outcomes_of_its_own_pair(self):
        first = member("E08", 1, "field_cc", 47, "cohort")
        twin = member("E08", 2, "field_cc", 47, "cohort")
        permit = member("P12", 1, "field_mn", 98, "permit")
        _, within = compare_families([first, twin, permit])
        self.assertEqual(within["E08"]["exact_sql_shared_between_pairs"], 0)
        other_pair = member("E08", 3, "field_cc", 47, "other_cohort")
        _, within = compare_families([first, twin, other_pair, permit])
        self.assertEqual(within["E08"]["exact_sql_shared_between_pairs"], 1)

    def test_one_failed_boundary_keeps_both_groups_out_of_storage(self):
        blocked = dict(admissible=False, reasons=["shared_group_lineage_or_fingerprint_between_families"])
        store = Mock()
        with TemporaryDirectory() as tmp, patch.object(registry, "OUT", Path(tmp)), \
                patch.object(publication, "_existing_report", return_value=None), \
                patch.object(registry, "audit_isolation", return_value=blocked) as screen:
            result = registry.publish(store)
            screened, used_store = screen.call_args.args
            self.assertIs(used_store, store)
            self.assertEqual({row["reference"]["family"] for row in screened}, {"P12", "E08"})
            self.assertEqual((result["status"], result["candidate_events"], result["admitted"]),
                             ("held_for_review", 120, 0))
            self.assertEqual(json.loads((Path(tmp) / "review.json").read_bytes()), result)
            self.assertFalse((Path(tmp) / "admission.json").exists())
            store.write.assert_not_called()
            store.register_artifact.assert_not_called()
