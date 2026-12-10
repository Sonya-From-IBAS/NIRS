"""Freeze and run the paired Kimi prompt pilot on routed training SQL."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import json
import sqlite3

from detector_llm import create_client
from mysql_kimi_routing_inputs import prepare_routing_prompt_inputs
from mysql_ml_evaluation import CLASSES
from mysql_ml_tuning import atomic_write
from report_mysql_kimi_routing_pilot import render, summarize
from run_mysql_llm_kimi import MODEL
from run_mysql_llm_pilot import attempt, digest
from smoke_mysql_llm_v3 import save
from storage import ROOT


OUT = ROOT / "results/mysql_kimi_routing_prompt_v3"
LOCAL = ROOT / ".local/mysql_kimi_routing_prompt_v3"
VARIANTS = ("sql_only", "with_candidates")
FIELDS = ("id", "sql_sha256", "group_id", "expected", "candidates", "mode", "messages_sha256", "status",
          "elapsed_s", "usage", "finish_reason", "label", "actual_model", "error_type", "http_status")


def published_decision(receipt, variant):
    """Keep local ML as the final label whenever Kimi has no usable answer."""
    valid = (receipt["status"] == "ok" and receipt.get("label") in CLASSES
             and isinstance(receipt.get("reason"), str) and bool(receipt["reason"].strip()))
    if (valid or receipt.get("actual_model")) and not expected_model(receipt):
        raise ValueError("Kimi response identifies a different model")
    if receipt["status"] == "ok" and not valid:
        raise ValueError("A successful Kimi receipt has an invalid decision")
    reason = receipt["reason"].strip() if valid else ""
    result = {key: receipt[key] for key in FIELDS if key in receipt}
    result.update(variant=variant, reason_present=bool(reason), reason_chars=len(reason),
                  final_label=receipt["label"] if valid else receipt["candidates"][0],
                  label_source="kimi" if valid else "ml_fallback")
    if not valid:
        result["fallback_reason"] = receipt.get("error_type") or receipt["status"]
        result.pop("label", None)
    return result


def expected_model(receipt):
    actual = receipt.get("actual_model") or ""
    return actual.removeprefix("hf:") == MODEL["model"].removeprefix("hf:")


def freeze():
    manifest, requests = prepare_routing_prompt_inputs()
    members = manifest["records"]
    if (set(requests) != set(VARIANTS) or len(members) != 25
            or manifest["model"] != MODEL["model"] or manifest["parameters"] != MODEL["parameters"]
            or manifest["attempt_cap"] != 50 or manifest["sdk_retries"] != 0
            or manifest["max_concurrency"] != 4):
        raise ValueError("Unexpected pilot population, model settings or request budget")
    for variant, batch in requests.items():
        for member, (meta, messages) in zip(members, batch, strict=True):
            if (any(member[key] != meta[key] for key in ("id", "sql_sha256", "group_id", "expected", "candidates"))
                    or member["messages_sha256"][variant] != meta["messages_sha256"]
                    or digest(messages) != meta["messages_sha256"] or meta["mode"] != MODEL["name"]):
                raise ValueError("Request differs from the frozen pair")
    path = OUT / "manifest.json"
    if path.exists():
        if json.loads(path.read_bytes()) != manifest:
            raise ValueError("This pilot directory is frozen for different requests")
    else:
        save(path, manifest)
    return manifest, requests


def waves(count):
    for start in range(0, count, 4):
        for phase in range(2):
            yield [(index, VARIANTS[(index + phase) % 2]) for index in range(start, min(start + 4, count))]


def run(manifest, requests):
    for variant in VARIANTS:
        (LOCAL / variant).mkdir(parents=True, exist_ok=True)
    total = manifest["attempt_cap"]
    archives = {variant: [] for variant in VARIANTS}
    with closing(sqlite3.connect(LOCAL / "run.lock.sqlite", timeout=0)) as lock:
        lock.execute("BEGIN IMMEDIATE")
        with create_client(MODEL) as client, ThreadPoolExecutor(max_workers=manifest["max_concurrency"]) as executor:
            finished = 0
            for block in waves(len(manifest["records"])):
                pending = [(variant, executor.submit(attempt, client, requests[variant][index], LOCAL / variant, MODEL))
                           for index, variant in block]
                transport_errors = []
                new_count = 0
                valid_count = 0
                for variant, future in pending:
                    receipt, sent = future.result()
                    archives[variant].append(published_decision(receipt, variant))
                    valid_count += receipt["status"] == "ok"
                    new_count += sent
                    if sent and receipt["status"] == "api_error":
                        transport_errors.append((receipt["id"], variant, receipt.get("http_status"), receipt.get("error_type")))
                finished += len(pending)
                print(f"{finished}/{total} received or resumed, new: {new_count}, valid: {valid_count}", flush=True)
                if transport_errors:
                    raise RuntimeError(f"Stopped after transport failure: {transport_errors}")
        for rows in archives.values():
            rows.sort(key=lambda row: row["id"])
        summary = summarize(manifest, archives)
        save(OUT / "responses.json", {"manifest_sha256": digest(manifest), "runs": archives})
        save(OUT / "summary.json", summary)
        atomic_write(OUT / "README.md", render(summary).encode())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--send", action="store_true", help="Send up to 50 reserved calls, without retries")
    args = parser.parse_args()
    manifest, requests = freeze()
    print(f"Frozen {len(manifest['records'])} training SQL, {manifest['attempt_cap']} planned requests", flush=True)
    if args.send:
        run(manifest, requests)


if __name__ == "__main__":
    main()
