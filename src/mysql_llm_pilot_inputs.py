"""Prepare the paired five-class prompt pilot from the pinned MySQL training partition."""
from hashlib import sha256
import json
import re

from mysql_ml_data import TARGET_CLASSES, _aligned_partition, _check_release
from smoke_mysql_llm_v3 import IDS as SMOKE_IDS, PROMPT_DOC
from storage import Storage


SEED = "mysql-sql-only-v3/llm/paired-train-20/v1"
SOURCES = ("superviz26", "privilege", "exfiltration", "obfuscated")


def _rank(purpose, key):
    return sha256(f"{SEED}/{purpose}/{key}".encode()).hexdigest()


def prepare_inputs():
    doc = PROMPT_DOC.read_text(encoding="utf-8")
    system, = re.findall(r"^```text\n(.*?)\n```$", doc, re.M | re.S)
    definitions = re.findall(r"^\| `([a-f0-9]{64})` \| (\w+) \| (.+?) \|$", doc, re.M)
    if len(definitions) != 5 or {label for _, label, _ in definitions} != TARGET_CLASSES:
        raise ValueError("Expected one demonstration per class in the prompt document")
    with Storage().connect() as con:
        _check_release(con)
        train = _aligned_partition(con, "train")
    indexed = {label["sql_sha256"]: {"sql_sha256": label["sql_sha256"], "sql": row["sql_text"],
                                     "group_id": label["group_id"], "expected": label["target_class"]}
               for row, label in zip(train.inputs, train.labels, strict=True)}
    smoke_groups = {indexed[key]["group_id"] for key in SMOKE_IDS}
    used = set(smoke_groups)
    shots = []
    for key, label, reason in definitions:
        row = indexed[key]
        if label != row["expected"] or row["group_id"] in smoke_groups:
            raise ValueError("Unexpected demonstration label or smoke-test overlap")
        used.add(row["group_id"])
        shots.append({"sql_sha256": key, "sql": row["sql"], "group_id": row["group_id"],
                      "label": label, "reason": reason})

    ranked = sorted(indexed.values(), key=lambda row: _rank("selection", row["sql_sha256"]))
    samples = []
    # Allocate the four non-legit classes first. Then take one legitimate SQL
    # from each source family, enforcing distinct groups for all twenty cases.
    requirements = [(label, None) for label in ("sqli", "privilege", "exfiltration", "obfuscated")
                    for _ in range(4)]
    requirements.extend(("legit", source) for source in SOURCES)
    for label, source in requirements:
        for row in ranked:
            group = row["group_id"]
            if (row["expected"] == label and group not in used
                    and (source is None or group.split("/")[0] == source)):
                samples.append(row)
                used.add(group)
                break
        else:
            raise ValueError(f"No unused training group for {label} from {source}")
    return system, shots, sorted(samples, key=lambda row: _rank("order", row["sql_sha256"]))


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
