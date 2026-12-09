import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from report_mysql_llm_300 import CANDIDATES, digest, partial_status, save, verify_receipt


class Model300ReportTest(unittest.TestCase):
    def test_partial_status_distinguishes_failure_unknown_and_unreserved(self):
        model = CANDIDATES["glm53"]
        rows = [dict(id=i, messages_sha256=str(i), expected="legit") for i in range(1, 4)]
        manifest = {"records": rows, "parameters": model["parameters"]}
        with TemporaryDirectory() as temp:
            path = Path(temp)
            save(path / "start.json", {"manifest_sha256": digest(manifest)})
            for i in (1, 2):
                (path / f"{i:02d}-glm53.reserved").write_text(str(i), encoding="ascii")
            save(path / "01-glm53.json", dict(rows[0], mode="glm53", status="invalid_response",
                                              finish_reason="stop", content="invalid JSON",
                                              usage={"total_tokens": 123}, elapsed_s=1))
            result = partial_status(path, manifest, model)
        self.assertEqual((result["reserved"], result["receipts"], result["valid"]), (2, 1, 0))
        self.assertEqual(result["unknown_outcome_ids"], [2])
        self.assertEqual(result["first_unreserved_id"], 3)
        self.assertEqual(result["errors"][0]["format_issue"], "invalid_json")
        self.assertNotIn("content", result["errors"][0])
        self.assertEqual(result["known_total_tokens"], 123)

    def test_wrong_model_does_not_count_as_a_valid_response(self):
        member = {"id": 1, "messages_sha256": "hash", "expected": "legit"}
        row = dict(member, status="ok", label="legit", mode="glm53", actual_model=CANDIDATES["gptoss120"]["model"])
        with self.assertRaisesRegex(ValueError, "receipt"):
            verify_receipt(row, member, CANDIDATES["glm53"])
