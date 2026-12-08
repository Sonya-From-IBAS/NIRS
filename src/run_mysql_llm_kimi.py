"""Replay the 20 frozen revision-2 few-shot messages with the project's Kimi model."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
from time import perf_counter, sleep

from detector_llm import MODELS, create_client
from run_mysql_llm_pilot import REVISION_OUT, attempt, digest, freeze
from smoke_mysql_llm_v3 import save
from storage import ROOT, Storage


MODEL = next(model for model in MODELS if model["name"] == "kimi31pro")
OUT = ROOT / "results/mysql_llm_v3_kimi20"
LOCAL = ROOT / ".local/mysql_llm_v3/kimi20"


def prepare():
    baseline = json.loads((REVISION_OUT / "manifest.json").read_text(encoding="utf-8"))
    requests, reproduced = freeze(revisions=True)
    if reproduced != baseline:
        raise ValueError("The original GPT-OSS manifest cannot be reproduced")
    population, replay = [], []
    for row in baseline["records"]:
        meta, messages = requests[row["id"], "revision_2"]
        if digest(messages) != row["messages_sha256"]["revision_2"]:
            raise ValueError("Messages differ from the GPT-OSS run")
        member = {k: meta[k] for k in ("id", "group_id", "expected", "sql_sha256", "messages_sha256")}
        population.append(member)
        replay.append(({**member, "mode": MODEL["name"]}, messages))
    manifest = {k: baseline[k] for k in ("release", "split", "prompt_mode", "demonstrations", "classes", "max_concurrency", "sdk_retries")}
    manifest.update(records=population, model=MODEL["model"], provider=MODEL["provider"],
                    parameters=MODEL["parameters"], attempt_cap=len(replay),
                    system_sha256=baseline["system_sha256"]["revision_2"], baseline_manifest_sha256=digest(baseline))
    path = OUT / "manifest.json"
    if path.exists() and json.loads(path.read_text(encoding="utf-8")) != manifest:
        raise ValueError("Kimi requests differ from the frozen run")
    if not path.exists():
        save(path, manifest)
    return manifest, replay


def run(manifest, requests):
    LOCAL.mkdir(parents=True, exist_ok=True)
    with Storage().connect(autocommit=True) as conn:
        if not conn.execute("SELECT pg_try_advisory_lock(hashtextextended(%s,0)) AS ok",
                            ("mysql-v3-kimi-20",)).fetchone()["ok"]:
            raise RuntimeError("The Kimi pilot is already running")
        records, new_calls = [], 0
        started = datetime.now(timezone.utc).isoformat()
        begin = perf_counter()
        # Check provider access on the first observation before sending parallel calls.
        waves = [requests[:1], *(requests[i:i+4] for i in range(1, len(requests), 4))]
        with create_client(MODEL) as client, ThreadPoolExecutor(max_workers=4) as pool:
            for wave in waves:
                work = [pool.submit(attempt, client, item, LOCAL, MODEL) for item in wave]
                outcomes = [task.result() for task in work]
                records.extend(row for row, _ in outcomes)
                new_calls += sum(sent for _, sent in outcomes)
                print(f"{len(records)}/{len(requests)}: {dict(Counter(row['status'] for row, _ in outcomes))}", flush=True)
                if len(records) < len(requests):
                    denied = [r for r, sent in outcomes if sent and r.get("http_status") in (400, 401, 402, 403, 404, 422)]
                    if denied:
                        raise RuntimeError(f"Provider rejected this configuration: HTTP {denied[0]['http_status']}")
                    waits = [r["retry_after_s"] for r, sent in outcomes if sent and r.get("http_status") == 429]
                    if waits:
                        if max(waits) > 300:
                            raise RuntimeError("Provider cooldown exceeds five minutes")
                        sleep(max(waits))
        timing_file = LOCAL / "timing.json"
        if new_calls or not timing_file.exists():
            save(timing_file, {"started_utc": started, "new_calls": new_calls,
                               "wall_s": round(perf_counter()-begin, 4) if new_calls == len(requests) else None})
        from report_mysql_llm_models import publish_kimi
        wall_s = json.loads(timing_file.read_text(encoding="utf-8"))["wall_s"]
        publish_kimi(OUT, REVISION_OUT, manifest, records, wall_s)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--send", action="store_true", help="Send one Kimi request per SQL, without retries")
    args = parser.parse_args()
    manifest, requests = prepare()
    if args.send:
        run(manifest, requests)
    else:
        print(f"Verified {len(requests)} identical few-shot inputs for {MODEL['model']}")
