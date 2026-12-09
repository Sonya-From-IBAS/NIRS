"""Run the frozen Kimi MySQL validation subset, with at most one attempt per SQL."""
import argparse
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import closing
from datetime import datetime, timezone
import json
import sqlite3
from time import monotonic, sleep

from detector_llm import create_client
from run_mysql_llm_kimi import MODEL
from run_mysql_llm_pilot import attempt, digest
from smoke_mysql_llm_v3 import save
from storage import ROOT


LOCAL = ROOT / ".local/mysql_llm_v3/validation500"
OUT = ROOT / "results/mysql_llm_v3_kimi500"


def collect(manifest):
    rows = []
    for member in manifest["records"]:
        stem = f"{member['id']:02d}-{MODEL['name']}"
        path = LOCAL / (stem + ".json")
        reservation = LOCAL / (stem + ".reserved")
        if not reservation.exists() or reservation.read_text(encoding="ascii") != member["messages_sha256"]:
            raise ValueError(f"No matching reservation for validation ID {member['id']}")
        if path.exists():
            row = json.loads(path.read_text(encoding="utf-8"))
            for key in ("id", "expected", "group_id", "sql_sha256", "messages_sha256"):
                if row[key] != member[key]:
                    raise ValueError(f"Receipt field {key} differs for ID {member['id']}")
            if row["mode"] != MODEL["name"]:
                raise ValueError("Unexpected validation mode")
            if row["status"] == "ok" and row["actual_model"].removeprefix("hf:") != MODEL["model"].removeprefix("hf:"):
                raise ValueError("Response came from another model")
        else:
            row = {**member, "mode": MODEL["name"], "status": "api_error",
                   "error_type": "interrupted_unknown_outcome", "elapsed_s": None, "usage": None}
        rows.append({k: v for k, v in row.items() if k not in ("content", "messages", "sql")})
    save(OUT / "responses.json", {"records": rows, "manifest_sha256": digest(manifest)})
    return rows


def dispatch(requests, concurrency):
    """Keep up to four calls in flight and pause new admissions on provider errors."""
    cursor, new_calls, completed = 0, 0, 0
    counts = Counter()
    cooldown = 0.0
    error_streak = 0
    with create_client(MODEL) as client, ThreadPoolExecutor(max_workers=concurrency) as pool:
        pending = set()
        while cursor < len(requests) or pending:
            limit = concurrency if completed else 1
            while cursor < len(requests) and len(pending) < limit and monotonic() >= cooldown:
                pending.add(pool.submit(attempt, client, requests[cursor], LOCAL, MODEL))
                cursor += 1
            if not pending:
                sleep(min(max(0, cooldown - monotonic()), 30))
                continue
            done, pending = wait(pending, return_when=FIRST_COMPLETED)
            for task in done:
                row, sent = task.result()
                completed += 1
                new_calls += int(sent)
                counts[row["status"]] += 1
                if sent and row["status"] == "api_error":
                    status = row.get("http_status")
                    if status in {400, 401, 402, 403, 404, 422}:
                        raise RuntimeError(f"Provider rejected this model or request (HTTP {status}, ID {row['id']})")
                    error_streak += 1
                    if status == 429 or error_streak >= concurrency:
                        delay = max(row.get("retry_after_s", 5), min(60, 2 ** min(error_streak, 6)))
                        cooldown = max(cooldown, monotonic() + delay)
                        print(f"Temporarily pausing new calls for {delay:.1f} s (HTTP {status})", flush=True)
                    if error_streak >= 10:
                        raise RuntimeError("Ten successive API errors, stopping submissions; saved attempts are preserved")
                elif sent:
                    error_streak = 0
                if completed == 1 or completed % 25 == 0:
                    print(f"{completed}/{len(requests)}, statuses={dict(counts)}", flush=True)
    return new_calls


def run(manifest, requests):
    if (len(requests) != 500 or manifest["attempt_cap"] != len(requests)
            or manifest["sdk_retries"] != 0 or manifest["max_concurrency"] != 4):
        raise ValueError("Unexpected Kimi validation budget or concurrency")
    LOCAL.mkdir(parents=True, exist_ok=True)
    # SQLite releases the local process lock even if a run is interrupted.
    with closing(sqlite3.connect(LOCAL / "run.lock.sqlite", timeout=0)) as conn:
        conn.execute("BEGIN IMMEDIATE")
        start_file = LOCAL / "start.json"
        if not start_file.exists():
            save(start_file, {"started_utc": datetime.now(timezone.utc).isoformat(),
                              "manifest_sha256": digest(manifest)})
        start = json.loads(start_file.read_text(encoding="utf-8"))
        if digest(manifest) != start["manifest_sha256"]:
            raise ValueError("Saved Kimi run belongs to a different manifest")
        new_calls = dispatch(requests, manifest["max_concurrency"])
        end = datetime.now(timezone.utc)
        timing_file = OUT / "timing.json"
        if new_calls or not timing_file.exists():
            save(timing_file, {**start, "finished_utc": end.isoformat(), "session_new_calls": new_calls,
                               "new_calls": len(list(LOCAL.glob("*.reserved"))),
                               "wall_s": (end - datetime.fromisoformat(start["started_utc"])).total_seconds()})
        rows = collect(manifest)
        print(f"Saved {len(rows)} validation outcomes", flush=True)


if __name__ == "__main__":
    from mysql_llm_validation_inputs import prepare_validation_inputs

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--send", action="store_true", help="Make up to 500 single attempts on the frozen MySQL validation IDs")
    args = parser.parse_args()
    manifest, requests = prepare_validation_inputs()
    if args.send:
        run(manifest, requests)
    else:
        print(f"Verified {len(requests)} validation inputs for {MODEL['model']}")
