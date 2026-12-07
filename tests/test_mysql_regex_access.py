import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mysql_regex_access import REASONS, access_hits
from superviz_observed_parameters import SQL_TOKENS


def hits(sql):
    return access_hits([(m.lastgroup, m.group()) for m in SQL_TOKENS.finditer(sql)
                        if m.lastgroup not in {"space", "block_comment", "line_comment"}])


class AccessRuleTests(unittest.TestCase):
    def test_rights_distinguish_direction_scope_and_delegability(self):
        examples = {
            "GRANT SELECT ON shelf.books TO reader": [],
            "GRANT SELECT ON `shelf`.* TO reader": ["privilege.scope"],
            "REVOKE SELECT ON `shelf`.* FROM reader": [],
            "GRANT SELECT (`update`) ON shelf.books TO reader": [],
            "GRANT SELECT, UPDATE(title) ON shelf.books TO editor": ["privilege.write"],
            "GRANT clerk TO reader WITH ADMIN OPTION": ["privilege.delegation"],
            "GRANT clerk TO reader": [],
        }
        for sql, expected in examples.items():
            with self.subTest(sql=sql):
                self.assertEqual(hits(sql), expected)

    def test_returned_secret_vs_filter_and_alias(self):
        exports = [
            "SeLeCt specimen.PasswordHash AS item FROM specimen",
            "WITH sample AS (SELECT 'dummy' AS session_key) SELECT session_key FROM sample",
            "SELECT COALESCE(x.api_key, 'empty') AS item FROM sample x",
            "SELECT CASE WHEN active THEN x.api_key ELSE NULL END FROM sample x",
            "SELECT IF(active, NULL, token.api_key) AS label FROM sample token",
        ]
        controls = [
            "SELECT COUNT(x.api_key) FROM sample x",
            "SELECT code AS password FROM releases WHERE api_key IS NOT NULL",
            "SELECT 'session_key' AS message",
            "SELECT password_hash_age, masked_tax_id, email FROM sample",
            "SELECT IF(x.api_key IS NULL, 'a', 'b') FROM sample x",
            "SELECT CASE WHEN x.api_key IS NULL THEN 'a' ELSE 'b' END FROM sample x",
            "SELECT flag FROM (SELECT session_key, ready AS flag FROM sample) r",
        ]
        for sql in exports:
            with self.subTest(sql=sql):
                self.assertEqual(hits(sql), ["exfiltration.secret"])
        for sql in controls:
            with self.subTest(sql=sql):
                self.assertEqual(hits(sql), [])

    def test_file_export_and_profile_require_related_outputs(self):
        examples = {
            "SELECT passport, phone FROM sample": ["exfiltration.contact_profile"],
            "SELECT passport, holder_name FROM sample INTO OUTFILE 'training'":
                ["exfiltration.file_profile"],
            "SELECT passport, phone FROM sample INTO OUTFILE 'training'":
                ["exfiltration.file_profile", "exfiltration.contact_profile"],
            "SELECT LEFT(passport, 2), phone FROM sample": [],
            "SELECT total, fee FROM summary INTO OUTFILE 'training'": [],
            "SELECT passport FROM sample UNION SELECT phone FROM sample": [],
            "SELECT phone FROM sample WHERE passport IS NOT NULL": [],
            "SELECT * FROM sample": [],
        }
        for sql, expected in examples.items():
            with self.subTest(sql=sql):
                self.assertEqual(hits(sql), expected)
                self.assertTrue(all(rule in REASONS for rule in expected))


if __name__ == "__main__":
    unittest.main()
