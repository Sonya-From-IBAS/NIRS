"""Repeat the original GLM validation misses once, preserving each SQL and its prompt."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import closing
import sqlite3
from time import sleep

from detector_llm import create_client
from report_mysql_llm_300 import verify_receipt
from report_mysql_llm_validation import read
from run_mysql_llm_300 import CANDIDATES, SELECTION, prepare, roots
from run_mysql_llm_pilot import MODES, attempt, digest
from smoke_mysql_llm_v3 import save


MODEL = CANDIDATES["glm53"]
LOCAL, ORIGINAL = roots("glm53")
OUT = ORIGINAL / "retry_16384"
CACHE = LOCAL.with_name("glm53_300_retry_16384")
RETRY = {**MODEL, "parameters": {**MODEL["parameters"], "max_tokens": 16384}, "timeout_s": 420}


def retry_requests(mode):
    manifest, requests = prepare(MODEL, mode, read(SELECTION), ORIGINAL)
    original = read(ORIGINAL / mode / "responses.json")
    manifest_hash = digest(manifest)
    if original["manifest_sha256"] != manifest_hash or manifest["parameters"]["max_tokens"] != 8192:
        raise ValueError("Unexpected original run")
    selected = []
    for row, member, (meta, messages) in zip(original["records"], manifest["records"], requests, strict=True):
        verify_receipt(row, member, MODEL)
        if row["status"] == "ok":
            continue
        if row["status"] != "invalid_response" or digest(messages) != row["messages_sha256"]:
            raise ValueError(f"Unexpected original failure or messages at {mode} ID {row['id']}")
        details = dict(meta, model=MODEL["model"], provider=MODEL["provider"], revision=manifest["revision"],
                       prompt_mode=mode, parameters=RETRY["parameters"], timeout_s=RETRY["timeout_s"],
                       original_manifest_sha256=manifest_hash)
        selected.append((details, messages))
    if len(selected) != {"zero_shot": 14, "few_shot": 7}[mode]:
        raise ValueError("Unexpected retry population")
    return selected


def send_mode(mode, requests, client):
    path = OUT / mode / "responses.json"
    local = CACHE / mode
    local.mkdir(parents=True, exist_ok=True)
    members = {meta["id"]: meta for meta, _ in requests}
    saved = {}
    if path.exists():
        for row in read(path)["records"]:
            verify_receipt(row, members[row["id"]], RETRY)
            if row["id"] in saved:
                raise ValueError("Duplicate stored retry")
            saved[row["id"]] = row
    pending = [request for request in requests if request[0]["id"] not in saved]
    with ThreadPoolExecutor(max_workers=4) as pool:
        while pending:
            width = 4 if saved else 1
            wave, pending = pending[:width], pending[width:]
            print(f"{mode} start {[m['id'] for m, _ in wave]}", flush=True)
            futures = [pool.submit(attempt, client, request, local, RETRY) for request in wave]
            failures, cooldown = [], 0
            for future in as_completed(futures):
                row, _ = future.result()
                verify_receipt(row, members[row["id"]], RETRY)
                saved[row["id"]] = {k: v for k, v in row.items() if k not in ("content", "messages", "sql")}
                save(path, {"records": [saved[i] for i in sorted(saved)]})
                print(f"{mode} ID {row['id']} {row['status']} {row.get('finish_reason')} "
                      f"({len(saved)}/{len(requests)})", flush=True)
                if row["status"] == "api_error":
                    if row.get("http_status") == 429:
                        cooldown = max(cooldown, row.get("retry_after_s", 30))
                    else:
                        failures.append((row["id"], row.get("http_status"), row.get("error_type")))
            if failures:
                raise RuntimeError(f"API error; all completed attempts in this wave were saved: {failures}")
            if cooldown and pending:
                print(f"Waiting {cooldown}s before the next unsent request", flush=True)
                sleep(cooldown)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--send", action="store_true", help="Send one retry per original miss through Synthetic")
    args = parser.parse_args()
    prepared = {mode: retry_requests(mode) for mode in MODES}
    for mode, items in prepared.items():
        print(f"Verified {mode}: {len(items)} missing responses, identical messages, max_tokens=16384", flush=True)
    if args.send:
        CACHE.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(CACHE / "retry.lock.sqlite", timeout=0)) as conn:
            conn.execute("BEGIN IMMEDIATE")
            with create_client(RETRY) as client:
                for mode, items in prepared.items():
                    send_mode(mode, items, client)
