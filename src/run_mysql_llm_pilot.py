"""Paired 40-call prompt experiments on frozen v3 training queries."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from hashlib import sha256
import json
from time import perf_counter, sleep

from detector_llm import create_client
from mysql_llm_pilot_inputs import messages_for, prepare_inputs
from mysql_ml_data import BALANCED_RELEASE, TARGET_CLASSES
from mysql_ml_tuning import atomic_write
from smoke_mysql_llm_v3 import MODEL, classify_once, save
from storage import ROOT, Storage


LOCAL = ROOT / ".local/mysql_llm_v3/paired20"
OUT = ROOT / "results/mysql_llm_v3_pilot20"
MODES = ("zero_shot", "few_shot")
REVISIONS = ("revision_1", "revision_2")
REVISION_LOCAL = ROOT / ".local/mysql_llm_v3/revisions20"
REVISION_OUT = ROOT / "results/mysql_llm_v3_revisions20"


def digest(value):
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    return sha256(encoded).hexdigest()


def freeze(revisions=False):
    if revisions:
        from mysql_llm_revision_inputs import prepare_revision_inputs
        systems, shots, samples = prepare_revision_inputs()
        modes, folder = REVISIONS, REVISION_OUT
    else:
        system, shots, samples = prepare_inputs()
        systems = dict.fromkeys(MODES, system)
        modes, folder = MODES, OUT
    if (Counter(s["expected"] for s in samples) != {c: 4 for c in TARGET_CLASSES}
            or len({s["sql_sha256"] for s in samples}) != 20):
        raise ValueError("Expected 20 distinct inputs with four per class")
    requests, population = {}, []
    for i, row in enumerate(samples, 1):
        member = {k: row[k] for k in ("sql_sha256", "group_id", "expected")}
        hashes = {}
        for mode in modes:
            messages = messages_for(systems[mode], shots, row["sql"], "few_shot" if revisions else mode)
            hashes[mode] = digest(messages)
            requests[i, mode] = ({"id": i, **member, "mode": mode, "messages_sha256": hashes[mode]}, messages)
        if revisions and requests[i, modes[0]][1][1:] != requests[i, modes[1]][1][1:]:
            raise ValueError("Both revisions must receive identical demonstrations and target SQL")
        population.append({"id": i, **member, "messages_sha256": hashes})
    manifest = {"release": BALANCED_RELEASE, "split": "train", "records": population, "classes": sorted(TARGET_CLASSES),
                "modes": list(modes), "model": MODEL["model"], "parameters": MODEL["parameters"],
                "provider": MODEL["provider"], "max_concurrency": 4, "attempt_cap": 40, "sdk_retries": 0,
                "system_sha256": ({m: sha256(systems[m].encode()).hexdigest() for m in modes}
                                  if revisions else sha256(system.encode()).hexdigest()),
                "demonstrations": [{k: s[k] for k in ("sql_sha256", "group_id", "label")} for s in shots]}
    if revisions:
        manifest["prompt_mode"] = "few_shot"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "manifest.json"
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != manifest:
            raise ValueError("This pilot directory is frozen for different requests")
    else:
        save(path, manifest)
    return requests, manifest


def attempt(client, request, local=None, model=MODEL):
    meta, messages = request
    local = LOCAL if local is None else local
    stem = f"{meta['id']:02d}-{meta['mode']}"
    receipt = local / (stem + ".json")
    reservation = local / (stem + ".reserved")
    if receipt.exists():
        data = json.loads(receipt.read_text(encoding="utf-8"))
        if any(data[k] != v for k, v in meta.items()):
            raise ValueError("Saved response differs from the frozen request")
        return data, False
    if reservation.exists():
        if reservation.read_text(encoding="ascii") != meta["messages_sha256"]:
            raise ValueError("Reservation belongs to a different request")
        return {**meta, "status": "api_error", "error_type": "interrupted_unknown_outcome",
                "elapsed_s": None, "usage": None}, False
    # Persist the reservation before sending. Never re-send an uncertain attempt.
    with reservation.open("x", encoding="ascii") as f:
        f.write(meta["messages_sha256"])
    data = {**meta, **classify_once(client, messages, model)}
    save(receipt, data)
    return data, True


def run(revisions=False):
    local = REVISION_LOCAL if revisions else LOCAL
    modes = REVISIONS if revisions else MODES
    local.mkdir(parents=True, exist_ok=True)
    # The DB session lock is released automatically if the process exits.
    with Storage().connect(autocommit=True) as conn:
        lock = conn.execute("SELECT pg_try_advisory_lock(hashtextextended(%s,0)) AS ok",
                            ("mysql-v3-paired-20-llm" + ("-revisions" if revisions else ""),)).fetchone()
        if not lock["ok"]:
            raise RuntimeError("Pilot already running")
        requests, manifest = freeze(revisions)
        with create_client(MODEL) as client, ThreadPoolExecutor(max_workers=4) as pool:
            records = []
            started = datetime.now(timezone.utc).isoformat()
            clock = perf_counter()
            new_count = 0
            for block in range(0, 20, 4):
                for phase in range(2):
                    # Every wave has two of each prompt, each paired SQL visits both modes.
                    keys = [(block + j + 1, modes[(j + phase + block // 4) % 2]) for j in range(4)]
                    futures = [pool.submit(attempt, client, requests[k], local) for k in keys]
                    wave = [f.result() for f in futures]
                    records.extend(r for r, _ in wave)
                    new_count += sum(sent for _, sent in wave)
                    print(f"{len(records)}/40, {dict(Counter(r['status'] for r, _ in wave))}", flush=True)
                    if len(records) < 40:
                        if any(sent and r.get("http_status") in (401, 402, 403) for r, sent in wave):
                            raise RuntimeError("Provider denied access or billing; remaining requests were not sent")
                        if any(sent and r.get("http_status") == 429 for r, sent in wave):
                            pause = max(r.get("retry_after_s", 5) for r, sent in wave if sent and r.get("http_status") == 429)
                            if pause > 300:
                                raise RuntimeError("Provider requests a cooldown over five minutes")
                            sleep(pause)
            elapsed = round(perf_counter() - clock, 4)
        timing_file = local / "timing.json"
        if new_count or not timing_file.exists():
            save(timing_file, {"started_utc": started, "elapsed_s": elapsed,
                               "wall_s": elapsed if new_count == 40 else None, "new_calls": new_count})
        timing = json.loads(timing_file.read_text(encoding="utf-8"))
        publish(records, manifest, timing)


def publish(records, manifest, timing):
    modes = manifest["modes"]
    if tuple(modes) == REVISIONS:
        from report_mysql_llm_pilot import render_revisions as render, summarize_revisions as summarize
        folder = REVISION_OUT
    else:
        from report_mysql_llm_pilot import render, summarize
        folder = OUT
    records.sort(key=lambda r: (r["id"], modes.index(r["mode"])))
    # Archive verbatim responses locally. The public file needs only decisions and reasons.
    public = [{k: v for k, v in r.items() if k != "content"} for r in records]
    summary = summarize(public, timing["wall_s"])
    save(folder / "responses.json", {"records": public, "manifest_sha256": digest(manifest)})
    save(folder / "summary.json", summary)
    atomic_write(folder / "README.md", render(summary, public).encode())
    print(folder.name, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--send", action="store_true", help="Send up to the 40 reserved calls, no retries")
    parser.add_argument("--revisions", action="store_true", help="Compare system instructions using identical few-shot examples")
    args = parser.parse_args()
    if args.send:
        run(args.revisions)
    else:
        _, manifest = freeze(args.revisions)
        print(f"Frozen {len(manifest['records'])} training SQL, {manifest['attempt_cap']} planned requests")
