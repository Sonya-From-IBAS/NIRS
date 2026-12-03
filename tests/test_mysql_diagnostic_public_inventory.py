import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mysql_diagnostic_public_inventory import HASHES, _screen_superviz


def event(rid, app, op):
    row = dict(id=rid, label="legit", application=app, operation=op, campaign="",
               previous_role="unused_reservoir", evaluated_in_db="0", role="test", parameter_origin="absent")
    row.update({f"{part}_{kind}":f"{rid}-{part}-{kind}" for kind in HASHES for part in ("sql", "template")})
    row.update(dict.fromkeys(("has_sql", "has_template", "has_operation"), "1"))
    row.update(dict.fromkeys(("has_type_hint", "has_supplied_params", "has_request", "has_policy"), "0"))
    return row


class PublicInventoryTests(unittest.TestCase):
    def test_unselected_bridge_to_historical_calibration_blocks_the_whole_group(self):
        used = event("u", "A", "old")
        used["previous_role"] = "calibration"
        bridge = event("b", "B", "old2")
        bridge["sql_shape"] = used["template_shape"]
        linked = event("c", "B", "another")
        linked["campaign"] = bridge["campaign"] = "campaign-1"
        free = event("d", "C", "clean")
        free["campaign"] = "campaign-1"  # Namespaced to another application.
        old = {r["id"]:r for r in (used, bridge, linked, free)}
        selected = {"e":event("e", "D", "selected")}
        screen = _screen_superviz(old, selected)
        self.assertEqual(screen["connected_operation_groups"], 3)
        self.assertEqual(screen["groups_without_v3_member"], 2)
        self.assertEqual(screen["remaining_after_historical_group_screen_by_class"], {"legit":1, "sqli":0})

    def test_repeated_id_must_identify_the_same_operation_and_reference(self):
        original = event("x", "A", "old")
        with self.assertRaisesRegex(ValueError, "shared event ID"):
            _screen_superviz({"x":original}, {"x":dict(original, label="sqli")})


if __name__ == "__main__":
    unittest.main()
