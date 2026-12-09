import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import mysql_llm_validation_inputs as inputs


class ValidationInputsTest(unittest.TestCase):
    def test_archived_modes_share_every_row_and_inference_setting(self):
        few = json.loads((inputs.OUT / "manifest.json").read_bytes())
        zero = json.loads((inputs.OUT / "zero_shot/manifest.json").read_bytes())
        self.assertEqual(few["prompt_mode"], "few_shot")
        self.assertEqual(zero["prompt_mode"], "zero_shot")
        self.assertEqual(len(few["demonstrations"]), 5)
        self.assertEqual(zero["demonstrations"], [])
        self.assertEqual(len(few["records"]), 500)
        for few_record, zero_record in zip(few["records"], zero["records"], strict=True):
            self.assertNotEqual(few_record["messages_sha256"], zero_record["messages_sha256"])
            self.assertEqual(few_record, {**zero_record, "messages_sha256": few_record["messages_sha256"]})
        self.assertEqual(few, {**zero, "records": few["records"], "demonstrations": few["demonstrations"],
                               "prompt_mode": "few_shot"})

    @unittest.skipUnless(inputs.BUNDLE.is_file(), "Local frozen development bundle required for replay")
    def test_zero_shot_replay_omits_only_the_five_examples(self):
        archived_few = (inputs.OUT / "manifest.json").read_bytes()
        archived_zero = (inputs.OUT / "zero_shot/manifest.json").read_bytes()
        with tempfile.TemporaryDirectory() as name, patch.object(inputs, "OUT", Path(name)):
            path = inputs.OUT / "manifest.json"
            path.write_bytes(archived_few)
            _, few_requests = inputs.prepare_validation_inputs()
            self.assertEqual(path.read_bytes(), archived_few)
            zero, zero_requests = inputs.prepare_validation_inputs(mode="zero_shot")
            self.assertEqual(zero, json.loads(archived_zero))
            self.assertEqual(json.loads((inputs.OUT / "zero_shot/manifest.json").read_bytes()), zero)
        for (few_meta, few_messages), (zero_meta, zero_messages) in zip(few_requests, zero_requests, strict=True):
            self.assertEqual(len(few_messages), 12)
            self.assertEqual([msg["role"] for msg in zero_messages], ["system", "user"])
            self.assertEqual(zero_messages, [few_messages[0], few_messages[-1]])
            self.assertEqual(zero_meta, {**few_meta, "messages_sha256": inputs.digest(zero_messages)})
            self.assertEqual(zero_meta["mode"], "kimi31pro")
