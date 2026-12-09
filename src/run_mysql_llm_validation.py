"""Validate Kimi on the same 500 SQLs, once per SQL and prompt mode."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import closing
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
from time import perf_counter

from detector_llm import create_client
from run_mysql_llm_kimi import MODEL
from run_mysql_llm_pilot import attempt, digest
from smoke_mysql_llm_v3 import save
from storage import ROOT


LOCAL = ROOT / ".local/mysql_llm_v3/validation500"
OUT = ROOT / "results/mysql_llm_v3_kimi500"
PORTION_SIZE = 25
LENGTH_CONTINUATION_MODELS = ("glm53", "qwen38")


def collect(manifest, local=None, out=None, *, model=MODEL):
    local = LOCAL if local is None else local
    out = OUT if out is None else out
    rows = []
    for member in manifest["records"]:
        stem = f"{member['id']:02d}-{model['name']}"
        path = local / (stem + ".json")
        reservation = local / (stem + ".reserved")
        if not reservation.exists() or reservation.read_text(encoding="ascii") != member["messages_sha256"]:
            raise ValueError(f"No matching reservation for validation ID {member['id']}")
        if path.exists():
            row = json.loads(path.read_text(encoding="utf-8"))
            for key in ("id", "expected", "group_id", "sql_sha256", "messages_sha256"):
                if row[key] != member[key]:
                    raise ValueError(f"Receipt field {key} differs for ID {member['id']}")
            if row["mode"] != model["name"]:
                raise ValueError("Unexpected validation mode")
            if row["status"] == "ok" and row["actual_model"].removeprefix("hf:") != model["model"].removeprefix("hf:"):
                raise ValueError("Response came from another model")
        else:
            row = {**member, "mode": model["name"], "status": "api_error",
                   "error_type": "interrupted_unknown_outcome", "elapsed_s": None, "usage": None}
        rows.append({k: v for k, v in row.items() if k not in ("content", "messages", "sql")})
    save(out / "responses.json", {"records": rows, "manifest_sha256": digest(manifest)})
    return rows


def confirmed_prefix(manifest, checkpoint, local, *, model=MODEL):
    """Verify every archived result before skipping an explicitly reviewed prefix."""
    snapshot = json.loads(checkpoint.read_text(encoding="utf-8"))
    rows = snapshot["records"]
    if (snapshot["manifest_sha256"] != digest(manifest) or snapshot["mode"] != manifest["prompt_mode"]
            or snapshot["attempted"] != len(rows) or not 0 < len(rows) <= len(manifest["records"])):
        raise ValueError("Checkpoint does not match this validation manifest")
    valid = 0
    for i, (saved, member) in enumerate(zip(rows, manifest["records"]), 1):
        if saved["id"] != i or any(saved[k] != member[k] for k in ("id", "expected", "group_id", "sql_sha256", "messages_sha256")):
            raise ValueError(f"Checkpoint differs from validation ID {i}")
        stem = f"{i:02d}-{model['name']}"
        receipt = json.loads((local / (stem + ".json")).read_text(encoding="utf-8"))
        if ((local / (stem + ".reserved")).read_text(encoding="ascii") != member["messages_sha256"]
                or any(receipt.get(k) != v for k, v in saved.items())):
            raise ValueError(f"Local receipt differs from checkpoint at ID {i}")
        valid += receipt["status"] == "ok"
    return len(rows), valid


def dispatch(requests, concurrency, local=None, *, resume_after=0, previous_valid=0, model=MODEL,
             continue_on_length=False, continue_on_empty=False):
    """Announce each portion and apply the same failure policy to new and cached receipts."""
    if continue_on_length and model["name"] not in LENGTH_CONTINUATION_MODELS:
        raise ValueError(f"Continuing after a token limit is not configured for {model['name']}")
    if continue_on_empty and model["name"] != "qwen38":
        raise ValueError("Continuing after empty final content is configured only for Qwen")
    local = LOCAL if local is None else local
    completed, new_calls = previous_valid, 0
    with create_client(model) as client, ThreadPoolExecutor(max_workers=concurrency) as pool:
        for start in range(resume_after // PORTION_SIZE * PORTION_SIZE, len(requests), PORTION_SIZE):
            stop = min(start + PORTION_SIZE, len(requests))
            cursor = max(start, resume_after)
            print(f"PORTION START {cursor + 1}-{stop} of {len(requests)}", flush=True)
            while cursor < stop:
                # The first call checks access. Later waves finish before the next wave starts.
                width = concurrency if cursor else 1
                wave = requests[cursor:min(cursor + width, stop)]
                tasks = {pool.submit(attempt, client, req, local, model): req[0]["id"] for req in wave}
                for task in as_completed(tasks):
                    request_id = tasks[task]
                    try:
                        row, sent = task.result()
                    except Exception as exc:
                        print(f"STOP ID {request_id} local error {type(exc).__name__}", flush=True)
                        raise
                    actual_model = row.get("actual_model") or ""
                    same_model = actual_model.removeprefix("hf:") == model["model"].removeprefix("hf:")
                    new_calls += int(sent)
                    if (continue_on_length and same_model and row["status"] == "invalid_response"
                            and row.get("finish_reason") == "length"):
                        print(f"NO LABEL ID {request_id}, finish=length. Continuing.", flush=True)
                        continue
                    if (continue_on_empty and same_model and row["status"] == "invalid_response"
                            and row.get("finish_reason") == "stop" and "content" in row
                            and row["content"] in (None, "")):
                        print(f"NO LABEL ID {request_id}, empty final content. Continuing.", flush=True)
                        continue
                    if row["status"] != "ok" or not same_model:
                        detail = (f"ID {request_id}, status={row['status']}, HTTP={row.get('http_status')}, "
                                  f"type={row.get('error_type')}, finish={row.get('finish_reason')}, model={actual_model}")
                        print(f"STOP {detail}. In-flight calls will finish.", flush=True)
                        raise RuntimeError(detail)
                    completed += 1
                cursor += len(wave)
            print(f"PORTION DONE {start + 1}-{stop}, valid {completed}/{len(requests)}", flush=True)
    return new_calls


def run(manifest, requests, checkpoint=None):
    mode = manifest["prompt_mode"]
    local, out = (LOCAL, OUT) if mode == "few_shot" else (LOCAL / mode, OUT / mode)
    run_validation(manifest, requests, model=MODEL, expected_rows=500, local=local, out=out,
                   lock_dir=LOCAL, checkpoint=checkpoint)


def run_validation(manifest, requests, *, model, expected_rows, local, out, lock_dir, checkpoint=None,
                   continue_on_length=False, continue_on_empty=False):
    if (len(requests) != expected_rows or manifest["attempt_cap"] != len(requests)
            or any(manifest[k] != model[k] for k in ("model", "provider", "parameters"))
            or manifest["sdk_retries"] != 0 or manifest["max_concurrency"] != 4):
        raise ValueError("Unexpected validation model, settings or request budget")
    mode = manifest["prompt_mode"]
    if mode not in ("zero_shot", "few_shot"):
        raise ValueError(f"Unknown validation mode: {mode}")
    local.mkdir(parents=True, exist_ok=True)
    # Both modes share a process lock and keep independent reservations and timers.
    with closing(sqlite3.connect(lock_dir / "run.lock.sqlite", timeout=0)) as conn:
        conn.execute("BEGIN IMMEDIATE")
        start_file = local / "start.json"
        if not start_file.exists():
            save(start_file, {"started_utc": datetime.now(timezone.utc).isoformat(),
                              "manifest_sha256": digest(manifest)})
        start = json.loads(start_file.read_text(encoding="utf-8"))
        if digest(manifest) != start["manifest_sha256"]:
            raise ValueError("Saved run belongs to a different manifest")
        resume_after, previous_valid = confirmed_prefix(manifest, checkpoint, local, model=model) if checkpoint else (0, 0)
        # Older interrupted runs have no session timer. Their last receipt bounds the active interval.
        original_start = datetime.fromisoformat(start["started_utc"])
        earlier_s = 0.0
        if resume_after:
            last_write = max((local / f"{i:02d}-{model['name']}.json").stat().st_mtime
                             for i in range(1, resume_after + 1))
            earlier_s = max(0.0, last_write - original_start.timestamp())
        print(f"Starting {mode} ({len(requests)} SQL)", flush=True)
        session_start = perf_counter()
        new_calls = dispatch(requests, manifest["max_concurrency"], local, resume_after=resume_after,
                             previous_valid=previous_valid, model=model, continue_on_length=continue_on_length,
                             continue_on_empty=continue_on_empty)
        session_s = perf_counter() - session_start
        end = datetime.now(timezone.utc)
        timing_file = out / "timing.json"
        if new_calls or not timing_file.exists():
            save(timing_file, {**start, "finished_utc": end.isoformat(), "session_new_calls": new_calls,
                               "new_calls": len(list(local.glob("*.reserved"))),
                               "wall_s": (end - original_start).total_seconds(),
                               "current_session_s": session_s, "previous_interval_s": earlier_s,
                               "resumed_after": resume_after})
        rows = collect(manifest, local, out, model=model)
        print(f"Saved {len(rows)} {mode} outcomes", flush=True)


if __name__ == "__main__":
    from mysql_llm_validation_inputs import prepare_validation_inputs

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("both", "zero_shot", "few_shot"), default="both")
    parser.add_argument("--resume-zero-checkpoint", type=Path, help="Verified zero-shot outcomes to retain before resuming")
    parser.add_argument("--send", action="store_true", help="One API attempt per SQL and selected mode (500 each)")
    args = parser.parse_args()
    modes = ("zero_shot", "few_shot") if args.mode == "both" else (args.mode,)
    prepared = [prepare_validation_inputs(mode) for mode in modes]
    for manifest, requests in prepared:
        if args.send:
            run(manifest, requests, args.resume_zero_checkpoint if manifest["prompt_mode"] == "zero_shot" else None)
        else:
            print(f"Verified {len(requests)} {manifest['prompt_mode']} inputs for {MODEL['model']}")
