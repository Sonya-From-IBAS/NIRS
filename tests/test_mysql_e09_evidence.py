import copy
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from verify_mysql_e09_evidence import consent_in_force, verify_events


def observation(changes):
    request = dict(subject_no=51, recipient_no=7, purpose_no=8, extract_version=2, operator_no=43,
                   request_no=801, decision_minute=100)
    entries = []
    for sequence, (action, minute, different_scope) in enumerate(changes, start=1):
        record = {k:request[k] for k in ("subject_no", "recipient_no", "purpose_no", "extract_version")}
        record.update(action=action, recorded_minute=minute, sequence=sequence)
        if different_scope is not None:
            record[different_scope] += 1
        entries.append(record)
    return dict(request=request, decision_sequence=len(entries)+1, consent_snapshot=dict(
        source="consent_registry", complete=True, as_of_minute=100, through_sequence=len(entries), entries=entries))


class ConsentEvidenceTests(unittest.TestCase):
    def test_scoped_consent_is_ordered_including_same_minute_renewal(self):
        self.assertFalse(consent_in_force(observation([])))
        self.assertFalse(consent_in_force(observation([("grant", 91, None), ("revoke", 100, None)])))
        self.assertTrue(consent_in_force(observation([
            ("grant", 91, None), ("revoke", 100, None), ("grant", 100, None)])))
        for field in ("subject_no", "recipient_no", "purpose_no", "extract_version"):
            with self.subTest(field=field):
                self.assertFalse(consent_in_force(observation([("grant", 99, field)])))
                self.assertTrue(consent_in_force(observation([("grant", 99, None), ("revoke", 100, field)])))

    def test_future_partial_corrupt_and_untrusted_journals_are_not_labelled(self):
        base = observation([("grant", 90, None), ("revoke", 91, None)])
        for path, value in ((("complete",), False), (("source",), "caller"), (("through_sequence",), 1),
                            (("as_of_minute",), 99), (("entries", 1, "recorded_minute"), 101),
                            (("entries", 1, "recorded_minute"), 89), (("entries", 1, "sequence"), 1),
                            (("entries", 0, "sequence"), True), (("entries", 1, "action"), "pending")):
            raw = copy.deepcopy(base)
            dest = raw["consent_snapshot"]
            for k in path[:-1]:
                dest = dest[k]
            dest[path[-1]] = value
            with self.subTest(path=path, value=value), self.assertRaises(ValueError):
                consent_in_force(raw)

    def test_all_frozen_pairs_pass_and_tampering_is_detected(self):
        from prepare_mysql_e09_events import build_events
        events = build_events()
        self.assertEqual(verify_events(events)["by_class"], {"legit":6, "exfiltration":6})
        for path, value in ((("input", "policy", "class"), "legit"), (("input", "request", "operator_no"), True),
                            (("input", "values"), [4, 5]), (("input", "sql"), "unbound"),
                            (("reference", "parent_id"), "previous"), (("target",), "wrong")):
            rows = copy.deepcopy(events)
            dest = rows[0]
            for k in path[:-1]:
                dest = dest[k]
            dest[path[-1]] = value
            with self.subTest(path=path), self.assertRaises(ValueError):
                verify_events(rows)
        # The request still has valid types and all counterparts agree. The frozen
        # source must nevertheless detect a substituted operator.
        rows = copy.deepcopy(events)
        for event in rows:
            event["input"]["request"]["operator_no"] += 1
        with self.assertRaisesRegex(ValueError, "source"):
            verify_events(rows)


if __name__ == "__main__":
    unittest.main()
