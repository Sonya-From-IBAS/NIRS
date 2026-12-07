import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mysql_sql_release_v2 import RELEASE, read_bundle, read_model_inputs, verify_transfer


class ReleaseIntegrity(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.file = Path(temp.name) / "bundle.jsonl"

    def record(self, number, split="train"):
        text = f" SELECT {number};\n"
        return dict(sql_sha256=hashlib.sha256(text.encode()).hexdigest(), sql_text=text,
                    sql_class="legit", obfuscated=None, source="fixture", source_id=str(number),
                    group_id="one-pair", split=split, evidence="ordinary projection", features={"columns": 1})

    def read(self, *rows):
        self.file.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        return read_bundle(self.file)

    def test_digest_independent_of_order_but_tracks_label_version(self):
        a, b = self.record(1), self.record(2)
        bundle = self.read(a, b)
        self.assertEqual(bundle.digest, self.read(b, a).digest)
        self.assertNotEqual(bundle.digest, self.read(a, dict(b, obfuscated=False)).digest)
        self.assertEqual(bundle.rows[a["sql_sha256"]]["sql_text"], " SELECT 1;\n")

    def test_related_rows_cannot_cross_partitions(self):
        with self.assertRaisesRegex(ValueError, "crosses split"):
            self.read(self.record(1), self.record(2, "transfer"))

    def test_duplicate_source_or_tampered_sql_rejected(self):
        a, b = self.record(1), self.record(2)
        for invalid, reason in ((dict(b, source_id=a["source_id"]), "duplicate source"),
                                (dict(b, sql_text=b["sql_text"].strip()), "fingerprint"),
                                (dict(b, obfuscated="unknown"), "boolean or null")):
            with self.subTest(reason=reason), self.assertRaisesRegex(ValueError, reason):
                self.read(a, invalid)

    def test_default_reader_is_train_only_and_omits_audit_fields(self):
        conn = Mock()
        conn.execute.return_value = [{"sql_sha256": "id", "sql_text": "SELECT 2",
                                      "features": {"columns": 1, "qa_parse_status": "ok"}}]
        self.assertEqual(list(read_model_inputs(conn)), [
            {"sql_sha256": "id", "sql_text": "SELECT 2", "features": {"columns": 1}}])
        query, parameters = conn.execute.call_args.args
        self.assertIn("m.split=%s", query)
        self.assertEqual(parameters, (RELEASE, "train"))

    def test_partial_transfer_is_reported_and_same_size_substitution_fails(self):
        a = self.record(1, "transfer")
        seal = self.file.with_name("seal.json")
        seal.write_text(json.dumps({
            "rows": 1, "sql_class": {"legit": 1}, "obfuscated": {"unknown": 1},
            "sha256": hashlib.sha256(a["sql_sha256"].encode("utf-8")).hexdigest()}), encoding="utf-8")
        result = verify_transfer(self.read(a), seal)
        self.assertIn("sqli", result["unrepresented_primary_classes"])
        self.assertEqual(result["unrepresented_obfuscation_targets"], ["true", "false"])
        with self.assertRaisesRegex(ValueError, "seal mismatch"):
            verify_transfer(self.read(self.record(2, "transfer")), seal)


if __name__ == "__main__":
    unittest.main()
