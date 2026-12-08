"""Prepare the paired five-class prompt pilot from the pinned MySQL training partition."""
from hashlib import sha256
import json
import re

from mysql_ml_data import TARGET_CLASSES, _aligned_partition, _check_release
from smoke_mysql_llm_v3 import IDS as SMOKE_IDS, PROMPT_DOC
from storage import Storage


SEED = "mysql-sql-only-v3/llm/paired-train-20/v1"
SOURCES = ("superviz26", "privilege", "exfiltration", "obfuscated")


def _rank(seed, purpose, key):
    return sha256(f"{seed}/{purpose}/{key}".encode()).hexdigest()


def prepare_inputs(*, seed=SEED, exclude_records=(), cover_exfiltration_scenarios=False):
    doc = PROMPT_DOC.read_text(encoding="utf-8")
    system, = re.findall(r"^```text\n(.*?)\n```$", doc, re.M | re.S)
    definitions = re.findall(r"^\| `([a-f0-9]{64})` \| (\w+) \| (.+?) \|$", doc, re.M)
    if len(definitions) != 5 or {label for _, label, _ in definitions} != TARGET_CLASSES:
        raise ValueError("Expected one demonstration per class in the prompt document")
    with Storage().connect() as con:
        _check_release(con)
        train = _aligned_partition(con, "train")
        scenarios = {}
        if cover_exfiltration_scenarios:
            scenarios = {r["sql_sha256"]: r["scenario"] for r in con.execute("""
                SELECT sql_sha256, evidence->>'scenario' AS scenario
                FROM nirs.mysql_sql_v2_membership
                WHERE split='train' AND source='authored_exfiltration' AND sql_class='exfiltration'
            """)}
            if set(scenarios.values()) != {"secret", "profile", "file"}:
                raise ValueError("Unexpected authored exfiltration scenario vocabulary")
    indexed = {label["sql_sha256"]: {"sql_sha256": label["sql_sha256"], "sql": row["sql_text"],
                                     "group_id": label["group_id"], "expected": label["target_class"]}
               for row, label in zip(train.inputs, train.labels, strict=True)}
    smoke_groups = {indexed[key]["group_id"] for key in SMOKE_IDS}
    used = set(smoke_groups)
    for previous in exclude_records:
        group = indexed[previous["sql_sha256"]]["group_id"]
        if group != previous["group_id"]:
            raise ValueError("Previous pilot group differs from the training release")
        used.add(group)
    shots = []
    for key, label, reason in definitions:
        row = indexed[key]
        if label != row["expected"] or row["group_id"] in smoke_groups:
            raise ValueError("Unexpected demonstration label or smoke-test overlap")
        used.add(row["group_id"])
        shots.append({"sql_sha256": key, "sql": row["sql"], "group_id": row["group_id"],
                      "label": label, "reason": reason})

    ranked = sorted(indexed.values(), key=lambda row: _rank(seed, "selection", row["sql_sha256"]))
    samples = []
    # Allocate the four non-legit classes first. Then take one legitimate SQL
    # from each source family, enforcing distinct groups for all twenty cases.
    requirements = []
    for label in ("sqli", "privilege", "exfiltration", "obfuscated"):
        mechanisms = ("secret", "profile", "file", None) if label == "exfiltration" and scenarios else (None,) * 4
        requirements.extend((label, None, mechanism) for mechanism in mechanisms)
    requirements.extend(("legit", source, None) for source in SOURCES)
    for label, source, mechanism in requirements:
        for row in ranked:
            group = row["group_id"]
            if (row["expected"] == label and group not in used
                    and (source is None or group.split("/")[0] == source)
                    and (mechanism is None or scenarios.get(row["sql_sha256"]) == mechanism)):
                samples.append(row)
                used.add(group)
                break
        else:
            raise ValueError(f"No unused training group for {label} from {source}")
    return system, shots, sorted(samples, key=lambda row: _rank(seed, "order", row["sql_sha256"]))


def messages_for(system, shots, sql, mode):
    if mode not in {"zero_shot", "few_shot"}:
        raise ValueError(f"Unknown prompt mode: {mode}")
    messages = [{"role": "system", "content": system}]
    if mode == "few_shot":
        if len(shots) != 5 or {row["label"] for row in shots} != TARGET_CLASSES:
            raise ValueError("Expected one training demonstration per class")
        for shot in shots:
            messages.append({"role": "user", "content": json.dumps({"sql": shot["sql"]}, ensure_ascii=False)})
            messages.append({"role": "assistant", "content": json.dumps(
                {"label": shot["label"], "reason": shot["reason"]}, ensure_ascii=False)})
    messages.append({"role": "user", "content": json.dumps({"sql": sql}, ensure_ascii=False)})
    return messages
