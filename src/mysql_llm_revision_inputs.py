"""Pair the two five-class system prompts on unseen training groups and fixed demonstrations."""
from hashlib import sha256
import json
import re

from mysql_llm_pilot_inputs import prepare_inputs
from smoke_mysql_llm_v3 import PROMPT_DOC
from storage import ROOT


REVISION_SEED = "mysql-sql-only-v3/llm/paired-revisions-20/v1"
PREVIOUS_MANIFEST = ROOT / "results/mysql_llm_v3_pilot20/manifest.json"
REVISION_DOC = PROMPT_DOC.with_name("mysql_llm_v3_ru_revision2.md")


def prepare_revision_inputs():
    previous = json.loads(PREVIOUS_MANIFEST.read_text(encoding="utf-8"))
    if previous["split"] != "train" or len(previous["records"]) != 20:
        raise ValueError("Expected the frozen 20-SQL training pilot")
    system, shots, samples = prepare_inputs(seed=REVISION_SEED, exclude_records=previous["records"],
                                            cover_exfiltration_scenarios=True)
    if sha256(system.encode()).hexdigest() != previous["system_sha256"]:
        raise ValueError("The original instruction differs from the previous pilot")
    shot_membership = [{k: s[k] for k in ("sql_sha256", "group_id", "label")} for s in shots]
    if shot_membership != previous["demonstrations"]:
        raise ValueError("Few-shot demonstrations or their ordering have changed")
    revised, = re.findall(r"^```text\n(.*?)\n```$", REVISION_DOC.read_text(encoding="utf-8"), re.M | re.S)
    if not revised.strip() or revised == system:
        raise ValueError("Expected a distinct second instruction")
    return {"revision_1": system, "revision_2": revised}, shots, samples
