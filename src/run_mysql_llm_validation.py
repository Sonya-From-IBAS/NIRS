"""Validate Kimi on the same 500 SQLs, once per SQL and prompt mode."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import closing
from datetime import datetime, timezone
import json
import sqlite3

from detector_llm import create_client
from run_mysql_llm_kimi import MODEL
from run_mysql_llm_pilot import attempt, digest
from smoke_mysql_llm_v3 import save
from storage import ROOT


LOCAL = ROOT / ".local/mysql_llm_v3/validation500"
OUT = ROOT / "results/mysql_llm_v3_kimi500"
PORTION_SIZE = 25


def collect(manifest, local=None, out=None):
    local = LOCAL if local is None else local
    out = OUT if out is None else out
    rows = []
    for member in manifest["records"]:
        stem = f"{member['id']:02d}-{MODEL['name']}"
        path = local / (stem + ".json")
        reservation = local / (stem + ".reserved")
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
    save(out / "responses.json", {"records": rows, "manifest_sha256": digest(manifest)})
    return rows


def dispatch(requests, concurrency, local=None):
    """Announce each portion and stop admissions on the first failure, including cached errors."""
    local = LOCAL if local is None else local
    completed, new_calls = 0, 0
    with create_client(MODEL) as client, ThreadPoolExecutor(max_workers=concurrency) as pool:
        for start in range(0, len(requests), PORTION_SIZE):
            stop = min(start + PORTION_SIZE, len(requests))
            print(f"PORTION START {start + 1}-{stop} of {len(requests)}", flush=True)
            cursor = start
            while cursor < stop:
                # The first call checks access. Later waves finish before the next wave starts.
                width = concurrency if cursor else 1
                wave = requests[cursor:min(cursor + width, stop)]
                tasks = {pool.submit(attempt, client, req, local, MODEL): req[0]["id"] for req in wave}
                for task in as_completed(tasks):
                    request_id = tasks[task]
                    try:
                        row, sent = task.result()
                    except Exception as exc:
                        print(f"STOP ID {request_id} local error {type(exc).__name__}", flush=True)
                        raise
                    actual_model = row.get("actual_model") or ""
                    if row["status"] != "ok" or actual_model.removeprefix("hf:") != MODEL["model"].removeprefix("hf:"):
                        detail = (f"ID {request_id}, status={row['status']}, HTTP={row.get('http_status')}, "
                                  f"type={row.get('error_type')}, finish={row.get('finish_reason')}, model={actual_model}")
                        print(f"STOP {detail}. In-flight calls will finish.", flush=True)
                        raise RuntimeError(detail)
                    new_calls += int(sent)
                    completed += 1
                cursor += len(wave)
            print(f"PORTION DONE {start + 1}-{stop}, valid {completed}/{len(requests)}", flush=True)
    return new_calls


def run(manifest, requests):
    if (len(requests) != 500 or manifest["attempt_cap"] != len(requests)
            or manifest["sdk_retries"] != 0 or manifest["max_concurrency"] != 4):
        raise ValueError("Unexpected Kimi validation budget or concurrency")
    mode = manifest["prompt_mode"]
    if mode not in ("zero_shot", "few_shot"):
        raise ValueError(f"Unknown validation mode: {mode}")
    local, out = (LOCAL, OUT) if mode == "few_shot" else (LOCAL / mode, OUT / mode)
    local.mkdir(parents=True, exist_ok=True)
    # Both modes share a process lock and keep independent reservations and timers.
    with closing(sqlite3.connect(LOCAL / "run.lock.sqlite", timeout=0)) as conn:
        conn.execute("BEGIN IMMEDIATE")
        start_file = local / "start.json"
        if not start_file.exists():
            save(start_file, {"started_utc": datetime.now(timezone.utc).isoformat(),
                              "manifest_sha256": digest(manifest)})
        start = json.loads(start_file.read_text(encoding="utf-8"))
        if digest(manifest) != start["manifest_sha256"]:
            raise ValueError("Saved Kimi run belongs to a different manifest")
        print(f"Starting {mode} ({len(requests)} SQL)", flush=True)
        new_calls = dispatch(requests, manifest["max_concurrency"], local)
        end = datetime.now(timezone.utc)
        timing_file = out / "timing.json"
        if new_calls or not timing_file.exists():
            save(timing_file, {**start, "finished_utc": end.isoformat(), "session_new_calls": new_calls,
                               "new_calls": len(list(local.glob("*.reserved"))),
                               "wall_s": (end - datetime.fromisoformat(start["started_utc"])).total_seconds()})
        rows = collect(manifest, local, out)
        print(f"Saved {len(rows)} {mode} outcomes", flush=True)


if __name__ == "__main__":
    from mysql_llm_validation_inputs import prepare_validation_inputs

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("both", "zero_shot", "few_shot"), default="both")
    parser.add_argument("--send", action="store_true", help="One API attempt per SQL and selected mode (500 each)")
    args = parser.parse_args()
    modes = ("zero_shot", "few_shot") if args.mode == "both" else (args.mode,)
    prepared = [prepare_validation_inputs(mode) for mode in modes]
    for manifest, requests in prepared:
        if args.send:
            run(manifest, requests)
        else:
            print(f"Verified {len(requests)} {manifest['prompt_mode']} inputs for {MODEL['model']}")
