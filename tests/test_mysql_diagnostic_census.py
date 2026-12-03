import sys
import unittest
from pathlib import Path
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mysql_diagnostic_reserve_inventory import DIAGNOSTIC_PURPOSE, _check_manifest, _diagnostic_admissions, _release_roles


class DiagnosticCensusTests(unittest.TestCase):
    def test_scoped_role_and_purpose_must_agree(self):
        conn = Mock()
        row = dict(release_id="held", data_role="diagnostic", purpose=DIAGNOSTIC_PURPOSE, n=12)
        conn.execute.return_value.fetchall.return_value = [row]
        self.assertEqual(_release_roles(conn), {"held":{"diagnostic":12}})
        for change in (dict(data_role="train"), dict(purpose=None)):
            conn.execute.return_value.fetchall.return_value = [dict(row, **change)]
            with self.assertRaises(ValueError):
                _release_roles(conn)

    def test_counts_alone_do_not_prove_the_registered_membership(self):
        labels = {"legit":6, "privilege":6}
        spec = dict(roles=["diagnostic"], dialect="mysql-8.4", counts=labels, groups=["one"],
                    rows=12, membership_sha256="hash")
        observed = dict(groups=["one"], identities_valid=True, seal="hash")
        _check_manifest(spec, labels, observed, labels)
        for change in (dict(groups=["other"]), dict(seal="different"), dict(identities_valid=False)):
            with self.assertRaises(ValueError):
                _check_manifest(spec, labels, dict(observed, **change), labels)

    def test_failed_identity_or_active_release_check_stops_counting(self):
        conn = Mock()
        conn.execute.return_value.fetchone.return_value = {"found":True}
        with self.assertRaisesRegex(ValueError, "not isolated"):
            _diagnostic_admissions(conn, {"held":{"diagnostic":12}}, ["legit", "privilege"])
        self.assertEqual(conn.execute.call_count, 1)


if __name__ == "__main__":
    unittest.main()
