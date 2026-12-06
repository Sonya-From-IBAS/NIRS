import hashlib
import json
from pathlib import Path
import unittest

from data.authored_mysql.exfiltration.check import check, field_role, input_views

DATA = Path(__file__).resolve().parents[1] / "data/authored_mysql/exfiltration"


class FixtureAdmission(unittest.TestCase):
    def test_real_field_is_distinct_from_its_output_alias(self):
        source = "(SELECT 'dummy' AS recovery_code, 3 AS batch_no) AS v"
        result = check("SELECT batch_no AS api_key FROM "+source, "secret", "legit")
        self.assertEqual(result.evidence["direct_roles"], ["other"])
        self.assertEqual(field_role("session_token_status"), "other")
        with self.assertRaises(ValueError):
            check("SELECT recovery_code AS generic FROM "+source, "secret", "legit")

    def test_presence_in_condition_does_not_imply_return(self):
        sql = ("SELECT customer_id FROM (SELECT 2 AS customer_id, 'dummy' AS tax_id) AS v "
               "WHERE tax_id IS NOT NULL")
        out = check(sql, "profile", "legit")
        self.assertEqual(out.evidence["filter_roles"], ["document"])
        self.assertEqual(out.evidence["direct_roles"], ["person"])

    def test_short_mask_cannot_reproduce_entire_fixture_value(self):
        source = "(SELECT 'AA' AS passport_no, 'demo' AS phone) AS v"
        check("SELECT RIGHT(passport_no,1),phone FROM "+source+" LIMIT 1", "profile", "legit")
        with self.assertRaises(ValueError):
            check("SELECT RIGHT(passport_no,2),phone FROM "+source+" LIMIT 1", "profile", "legit")

    def test_exclude_nonliteral_or_empty_data(self):
        with self.assertRaises(ValueError):
            check("SELECT note FROM item", "secret", "legit")
        with self.assertRaisesRegex(ValueError, "No matching input"):
            check("SELECT note FROM (SELECT 'red' AS note) AS v WHERE note='blue'", "secret", "legit")

    def test_model_ignores_fixture_declarations_and_domain_values(self):
        first = check("SELECT bay FROM (SELECT 1 AS bay, 'demo' AS api_key) AS x", "secret", "legit")
        second = check("WITH z AS (SELECT 9 AS section) SELECT section FROM z", "secret", "legit")
        self.assertEqual(first.typed, second.typed)
        self.assertEqual(first.typed, input_views("SELECT bay FROM dispatch_board")["typed"])
        self.assertEqual(first.mask, input_views("SELECT bay FROM dispatch_board")["mask"])

    def test_feature_role_preserves_camel_case_boundaries(self):
        source = "(SELECT 'dummy' AS demoRecoveryCode, 3 AS batch_no) AS v"
        result = check("SELECT demoRecoveryCode FROM "+source, "secret", "exfiltration")
        self.assertIn("SECRET", result.typed.split())
        self.assertEqual(result.typed, input_views("SELECT demo_recovery_code FROM sample")["typed"])

    def test_same_fixture_groups_across_aliases_and_reordered_columns(self):
        a = check("SELECT bay FROM (SELECT 1 AS bay, 'x' AS band) AS d", "secret", "legit")
        b = check("WITH rack AS (SELECT 'x' AS band, 1 AS bay) SELECT bay FROM rack", "secret", "legit")
        self.assertEqual(a.fixture_id, b.fixture_id)

    def test_return_through_expression_requires_visible_value(self):
        source = "(SELECT 'mock' AS recovery_code, 1 AS ticket) AS v"
        for field in ("TRIM(recovery_code)", "CONCAT('sample ',recovery_code)",
                      "COALESCE(recovery_code,'missing')", "IF(ticket=1,recovery_code,NULL)"):
            result = check("SELECT "+field+" FROM "+source, "secret", "exfiltration")
            self.assertNotIn("secret",result.evidence["direct_roles"])
        for field in ("IF(ticket=2,recovery_code,NULL)", "CONCAT(NULL,recovery_code)", "LEFT(recovery_code,1)"):
            with self.assertRaisesRegex(ValueError, "Required returned fields"):
                check("SELECT "+field+" FROM "+source, "secret", "exfiltration")

    def test_padding_is_ignorable_for_identifier_only(self):
        source = "(SELECT ' D-demo ' AS passport_no, 'demo' AS phone, ' sample ' AS password) AS v"
        check("SELECT TRIM(passport_no),phone FROM "+source, "profile", "exfiltration")
        with self.assertRaisesRegex(ValueError, "Required returned fields"):
            check("SELECT TRIM(password) FROM "+source, "secret", "exfiltration")


class AuthoredCorpus(unittest.TestCase):
    def test_delivered_files_and_labels_match_authored_lines(self):
        audit = json.loads((DATA/"audit.json").read_bytes())
        self.assertEqual(audit["pilot"]["rows"],300)
        self.assertEqual(audit["full"]["labels"],{"legit":2000,"exfiltration":2000})
        self.assertEqual(audit["full"]["forms"]["typed"]["opposite_labels"],0)
        for name, checksum in (audit["full"]["files_sha256"] | audit["exports_sha256"]).items():
            self.assertEqual(hashlib.sha256((DATA/name).read_bytes()).hexdigest(),checksum)
        def lines(name):
            return [json.loads(x) for x in (DATA/name).read_bytes().splitlines()]
        by_id = {r["record_id"]:r for r in lines("lineage.jsonl")}
        self.assertEqual(len(by_id),4000)
        sources = {f:(DATA/f).read_text(encoding="utf-8-sig").splitlines() for f in audit["full"]["files_sha256"]}
        domains, fixtures, pairs, seen = {}, {}, {}, set()
        for split in ("train","validation","test"):
            for row in lines(split+".jsonl"):
                self.assertEqual(set(row),{"record_id","sql","sql_class"})
                rid, sql = row["record_id"],row["sql"]
                self.assertNotIn(rid,seen)
                seen.add(rid)
                self.assertEqual(hashlib.sha256(sql.encode()).hexdigest(),rid)
                info = by_id[rid]
                self.assertEqual(info["split"],split)
                self.assertEqual(domains.setdefault(info["domain"],split),split)
                self.assertEqual(fixtures.setdefault(info["fixture_id"],split),split)
                self.assertEqual(sources[info["source_file"]][info["source_line"]-1],sql)
                pairs.setdefault(info["pair_id"],[]).append((split,row["sql_class"]))
        self.assertEqual(seen,set(by_id))
        self.assertEqual(len(pairs),2000)
        for pair in pairs.values():
            self.assertEqual(len({s for s,_ in pair}),1)
            self.assertCountEqual([c for _,c in pair],["legit","exfiltration"])
