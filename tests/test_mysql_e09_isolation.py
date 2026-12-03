import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import audit_mysql_e09_isolation as isolation


class ConsentIsolationTests(unittest.TestCase):
    def test_registered_comparison_excludes_e09_and_requires_the_p10_membership(self):
        event = dict(reference={"family":"E09"},
                     input=dict(application="consent_archive", operation="release_consented_extract"))
        with patch.object(isolation, "audit_registered_history",
                          return_value={"release_ids":[], "mysql":{"by_release_and_role":[]}}) as check:
            store = Mock()
            store.connect.return_value = unittest.mock.MagicMock()
            with self.assertRaisesRegex(ValueError, "Incomplete comparison"):
                isolation.audit_isolation([event], store)
            check.assert_called_once_with([event], store, excluded_release=isolation.VERSION)

    def test_equal_counts_do_not_substitute_for_pinned_identity(self):
        previous = isolation.PREVIOUS
        old = dict(status="admitted", spec=dict(release=previous, membership_sha256="original"))
        report = dict(release_ids=[previous], mysql=dict(by_release_and_role=[
            dict(release=previous, role="diagnostic", rows=12, unverified_normalization=0)]))
        observed = dict(rows=12, purpose="independent_mysql_diagnostic", registered_seal="original",
                        actual_seal="changed")
        with self.assertRaisesRegex(ValueError, "differs from"):
            isolation._check_p10(report, old, observed)
