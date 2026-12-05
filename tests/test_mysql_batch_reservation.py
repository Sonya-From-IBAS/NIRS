import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from check_mysql_reference_study_plan import DESIGN, check, json_file
from mysql_batch_reservation import load_reserved_keys, require_working_contract
from prepare_mysql_grouped_release import audit_boundaries
from prepare_mysql_joint_split import load_partition


class BatchReservationTests(unittest.TestCase):
    def test_exact_names_are_reserved_in_their_own_namespace(self):
        keys = load_reserved_keys()
        for field, value in (("application", "permit_redemption_office"),
                             ("operation", "activate_single_use_entitlement"), ("family", "p12"),
                             ("application", "metrology_intercomparison"), ("family", "o13"),
                             ("operation", "release_interlaboratory_statement"),
                             ("application", "payment_duty_registry"), ("family", "o14"),
                             ("operation", "review_scoped_duty_assignment"),
                             ("operation", "release_table_margins"), ("family", "p16"),
                             ("application", "wildlife_atlas")):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "reserved diagnostic " + field):
                require_working_contract(keys, {field:value})
        require_working_contract(keys, dict(application="P12", operation="release_cohort_report_archive", family="P120"))

    def test_reserved_report_operations_cannot_be_assigned_to_the_main_test(self):
        for operation in ("release_interlaboratory_statement", "review_scoped_duty_assignment"):
            with self.subTest(operation=operation):
                plan = json_file(DESIGN)
                plan["heldout_families"][-1]["report_operation"] = operation
                with self.assertRaisesRegex(ValueError, "reserved diagnostic operation"):
                    check(plan)

    def test_proposed_study_plan_rejects_reserved_heldout_operation(self):
        plan = json_file(DESIGN)
        plan["heldout_families"][0]["report_operation"] = "activate_single_use_entitlement"
        with self.assertRaisesRegex(ValueError, "reserved diagnostic operation"):
            check(plan)

    def test_working_release_rejects_a_reserved_family_before_publication(self):
        row = dict(id="one", role="validation", application="other", family="P12", component="local")
        with self.assertRaisesRegex(ValueError, "reserved diagnostic family"):
            audit_boundaries([row], [])

    def test_partition_reader_rejects_reserved_origin_hidden_by_working_alias(self):
        for catalog, source, context in (
                ({"operation":"activate_single_use_entitlement"}, "stored_route", {}),
                ({"application":"permit_redemption_office"}, "stored_route", {}),
                ({}, "activate_single_use_entitlement", {"operation":"local_route"}),
                ({}, "stored_route", {"application":"permit_redemption_office"})):
            with self.subTest(catalog=catalog, source=source, context=context):
                store = MagicMock()
                connection = store.connect.return_value.__enter__.return_value
                row = dict(record_id="one", domain="other", family="general", operation_id="local_op",
                           provenance=catalog, metadata={"source_metadata":{"context":context}, "source_operation_id":source})
                connection.execute.side_effect = [MagicMock(), [row]]
                with self.assertRaisesRegex(ValueError, "reserved diagnostic"):
                    list(load_partition("train", store))

    def test_partition_reader_rejects_reserved_family_in_direct_diagnostic_reference(self):
        store = MagicMock()
        connection = store.connect.return_value.__enter__.return_value
        row = dict(domain="alias", family="alias", operation_id="alias", provenance={}, metadata={
            "source_metadata":{"context":{}}, "source_operation_id":"alias", "diagnostic_reference":{"family":"P12"}})
        connection.execute.side_effect = [MagicMock(), [row]]
        with self.assertRaisesRegex(ValueError, "reserved diagnostic family"):
            list(load_partition("validation", store))


if __name__ == "__main__":
    unittest.main()
