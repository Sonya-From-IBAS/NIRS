import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from check_mysql_study_journal_parity import contrast, replay_snapshots


def event(receipt, final):
    trace = dict(request_id="r", decision_seq=40)
    for seq, phase, src, shown in ((10, "intake", "ticket_service", {"field": 7}),
                                   (20, "receipt", "review_log", receipt),
                                   (30, "presented", "handler_ingress", final)):
        trace[phase] = dict(seq=seq, source=src, visible=shown, complete=True, request_id="r", object_ref=18)
    return dict(resolved_card={"card_no": 18, "field": 7}, request_id="r", reference_evidence=trace)


class JournalParityTest(unittest.TestCase):
    def test_stage_and_coverage_come_from_snapshots(self):
        early = event({}, {})
        self.assertEqual(replay_snapshots(early, "field"), ("full", (1, 1, 0, 1, 1, 0)))
        late = event({"field": 7}, {"field": 8})
        self.assertEqual(replay_snapshots(late, "field"), ("full", (1, 0, 1, 1, 0, 1)))
        del late["reference_evidence"]["receipt"]
        self.assertEqual(replay_snapshots(late, "field"), ("partial", (1, 0, 1, 0, 0, 0)))
        del early["reference_evidence"]["presented"]
        self.assertEqual(replay_snapshots(early, "field"), ("partial", (0, 0, 0, 0, 0, 0)))
        self.assertEqual(replay_snapshots({}, "field"), ("absent", (0, 0, 0, 0, 0, 0)))

    def test_postdecision_or_uncorrelated_snapshot_is_rejected(self):
        row = event({}, {})
        row["reference_evidence"]["presented"]["seq"] = 40
        with self.assertRaises(ValueError):
            replay_snapshots(row, "field")
        row = event({}, {})
        row["reference_evidence"]["intake"]["request_id"] = "another"
        with self.assertRaises(ValueError):
            replay_snapshots(row, "field")

    def test_shared_profiles_and_irreducible_errors_have_distinct_denominators(self):
        sample = [dict(target="obfuscated", cause="controlled", bits="f")] * 3
        sample += [dict(target="privilege", cause="technical_fault", bits="f"),
                   dict(target="legit", cause="technical_fault", bits="f"),
                   dict(target="exfiltration", cause="unchanged", bits="other")]
        s = contrast(sample, "bits")
        self.assertEqual(s["base_fault"], dict(obfuscated_total=3, other_total=1, shared_profiles=1,
                                              obfuscated_with_other=3, other_with_obfuscated=1, minimum_two_way_errors=1))
        self.assertEqual(s["all_base"]["other_total"], 2)
