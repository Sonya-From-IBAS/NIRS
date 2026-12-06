"""Availability of retired corpus snapshots for their historical reproduction tests."""
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]
SNAPSHOTS = {
    "pilot": "data/scenarios/mysql_pilot/development_pairs.jsonl",
    "batch02": "data/scenarios/mysql_batch02/observations.jsonl",
    "batch03": "data/scenarios/mysql_batch03/observations.jsonl",
    "effect": "data/scenarios/mysql_effect_pilot/development_fit.jsonl",
    "corpus": "data/scenarios/mysql_corpus_v1/train/observations.jsonl.gz",
    "obfuscation": "data/pilots/mysql_obfuscation_v2/observations.jsonl",
    "coverage": "data/scenarios/mysql_policy_coverage_pilot_v1/observations.jsonl.gz",
    "study": "data/scenarios/mysql_reference_study_v1/train/observations.jsonl.gz",
}


def historical_snapshot(key):
    artifact = SNAPSHOTS[key]
    return unittest.skipUnless((ROOT / artifact).is_file(),
                               f"Retired corpus fixture {artifact}; reproduce this release at 9e7e437")
