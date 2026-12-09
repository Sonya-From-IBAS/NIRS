"""Freeze zero-shot or few-shot requests for the same 500 revision-3 Kimi validation rows."""
import argparse
from hashlib import sha256
import json
import re

from mysql_llm_pilot_inputs import messages_for
from mysql_ml_data import BALANCED_RELEASE, BUNDLE_SHA256, DEVELOPMENT_ROWS, TARGET_VERSION, _check_release
from prepare_mysql_llm_validation import OUTPUT, SIZE, local_summary, selection_manifest
from run_mysql_llm_kimi import MODEL, OUT3, PROMPT3, _freeze_manifest
from run_mysql_llm_pilot import digest
from smoke_mysql_llm_v3 import PROMPT_DOC
from storage import ROOT, Storage


OUT = ROOT / "results/mysql_llm_v3_kimi500"
BUNDLE = ROOT / ".local/superviz26_balanced/bundle.jsonl"
PILOT_SHA256 = "c050ef94ab5644e2824d28da6cd502b38fbb382c9d0269683f6f388ed8245824"
SELECTION_SHA256 = "073caddecb9c53a2536074728218881b4fa0af089639877b1c26d45b59d219a7"


def _bundle_rows(path):
    # This is the canonical, sorted JSONL that was deployed to PostgreSQL.
    # Reproduce migrations/010_mysql_sql_v3_targets.sql on the two development splits.
    content = path.read_bytes()
    if sha256(content).hexdigest() != BUNDLE_SHA256:
        raise ValueError("The local bundle differs from the frozen MySQL v3 release")
    for line in content.splitlines():
        row = json.loads(line)
        if row["split"] not in DEVELOPMENT_ROWS:
            continue
        flag = row["obfuscated"]
        if flag is True:
            target, basis = "obfuscated", "obfuscation_confirmed"
        elif flag is False:
            target, basis = row["sql_class"], "obfuscation_reviewed_false"
        elif "auxiliary_review" in row["evidence"]:
            target, basis = None, "obfuscation_ambiguous"
        else:
            target, basis = row["sql_class"], "obfuscation_unreviewed"
        member = {k: row[k] for k in ("sql_sha256", "sql_text", "group_id", "source", "split", "obfuscated")}
        yield dict(member, action_class=row["sql_class"], target_class=target, target_basis=basis)


def _database_rows():
    with Storage().connect() as con:
        _check_release(con)
        yield from con.execute("""
            SELECT t.sql_sha256, i.sql_text, t.group_id, m.source, t.split,
                   t.obfuscated, t.action_class, t.target_class, t.target_basis
            FROM nirs.mysql_sql_v3_targets t
            JOIN nirs.mysql_sql_v2_model_input i USING (release_id, sql_sha256)
            JOIN nirs.mysql_sql_v2_membership m USING (release_id, sql_sha256)
            WHERE t.release_id = %s AND t.split IN ('train', 'validation')
        """, (BALANCED_RELEASE,))


def _partitions(rows):
    parts = {split: {} for split in DEVELOPMENT_ROWS}
    for row in rows:
        part = parts[row["split"]]
        key = row["sql_sha256"]
        if key in part or sha256(row["sql_text"].encode()).hexdigest() != key:
            raise ValueError("Duplicate or invalid SQL fingerprint in development data")
        part[key] = row
    train, validation = parts["train"], parts["validation"]
    if {split: len(part) for split, part in parts.items()} != DEVELOPMENT_ROWS:
        raise ValueError("Unexpected development split sizes")
    if train.keys() & validation.keys() or (
        {r["group_id"] for r in train.values()} & {r["group_id"] for r in validation.values()}
    ):
        raise ValueError("SQL or group overlap between train and validation")
    eligible = {key: r for key, r in validation.items() if r["target_class"] is not None}
    if len(eligible) != len(validation) - 1:
        raise ValueError("Expected exactly one ambiguous validation annotation")
    return train, eligible


def _pilot_prompt(train):
    pilot = json.loads((OUT3 / "manifest.json").read_text(encoding="utf-8"))
    if digest(pilot) != PILOT_SHA256:
        raise ValueError("The archived Kimi revision-3 pilot has changed")
    if any(pilot[k] != MODEL[k] for k in ("model", "provider", "parameters")):
        raise ValueError("Kimi inference settings differ from the pilot")
    system, = re.findall(r"^```text\n(.*?)\n```$", PROMPT3.read_text(encoding="utf-8"), re.M | re.S)
    if sha256(system.encode()).hexdigest() != pilot["system_sha256"]:
        raise ValueError("Revision-3 instruction differs from the pilot")
    definitions = re.findall(r"^\| `([a-f0-9]{64})` \| (\w+) \| (.+?) \|$",
                             PROMPT_DOC.read_text(encoding="utf-8"), re.M)
    shots = []
    for key, label, reason in definitions:
        row = train[key]
        if row["target_class"] != label:
            raise ValueError("Training demonstration label changed")
        shots.append({"sql_sha256": key, "group_id": row["group_id"], "label": label,
                      "sql": row["sql_text"], "reason": reason})
    if [{k: s[k] for k in ("sql_sha256", "group_id", "label")} for s in shots] != pilot["demonstrations"]:
        raise ValueError("Training demonstration identity or order changed")
    for member in pilot["records"]:
        row = train[member["sql_sha256"]]
        if (row["group_id"] != member["group_id"] or row["target_class"] != member["expected"]
                or digest(messages_for(system, shots, row["sql_text"], "few_shot")) != member["messages_sha256"]):
            raise ValueError("The validation prompt cannot reproduce the Kimi pilot messages")
    return pilot, system, shots


def prepare_validation_inputs(mode="few_shot"):
    """Return a frozen manifest and (local scoring metadata, model messages) for each SQL."""
    if mode not in {"few_shot", "zero_shot"}:
        raise ValueError(f"Unknown prompt mode: {mode}")
    train, validation = _partitions(_bundle_rows(BUNDLE) if BUNDLE.is_file() else _database_rows())
    selection = json.loads((OUTPUT / "validation_500.json").read_text(encoding="utf-8"))
    if digest(selection) != SELECTION_SHA256 or selection_manifest(validation.values()) != selection:
        raise ValueError("The ordered validation selection differs from the frozen 500")
    local = local_summary(selection, validation)
    if local != json.loads((OUTPUT / "local_methods_500.json").read_text(encoding="utf-8")):
        raise ValueError("Saved ML or Regex scores differ from the selected validation rows")
    pilot, system, shots = _pilot_prompt(train)
    records, requests = [], []
    for index, key in enumerate(selection["sql_sha256"], 1):
        row = validation[key]
        messages = messages_for(system, shots, row["sql_text"], mode)
        member = {k: row[k] for k in ("sql_sha256", "group_id", "action_class", "obfuscated", "target_basis", "source")}
        record = {"id": index, **member, "expected": row["target_class"], "messages_sha256": digest(messages)}
        records.append(record)
        requests.append(({**record, "mode": MODEL["name"]}, messages))
    manifest = {k: pilot[k] for k in ("release", "revision", "model", "provider", "parameters",
                                       "prompt_mode", "system_sha256", "demonstrations", "classes",
                                       "max_concurrency", "sdk_retries")}
    manifest.update(split="validation", attempt_cap=SIZE, rows=SIZE, bundle_sha256=BUNDLE_SHA256,
                    target_version=TARGET_VERSION, pilot_manifest_sha256=PILOT_SHA256,
                    selection_manifest_sha256=SELECTION_SHA256, seed=selection["seed"],
                    parent_rows=len(validation), parent_sql_sha256=selection["parent_sql_sha256"],
                    subset_sql_sha256=selection["subset_sql_sha256"], class_counts=selection["classes"],
                    groups=selection["groups"], sqli_groups=selection["sqli_groups"], records=records)
    folder = OUT
    if mode == "zero_shot":
        manifest.update(prompt_mode=mode, demonstrations=[])
        folder = OUT / mode
    _freeze_manifest(folder / "manifest.json", manifest)
    return manifest, requests


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("few_shot", "zero_shot"), default="few_shot")
    manifest, requests = prepare_validation_inputs(parser.parse_args().mode)
    print(f"Verified {len(requests)} frozen validation requests, {manifest['model']}, "
          f"{manifest['revision']}, {manifest['prompt_mode']}")
