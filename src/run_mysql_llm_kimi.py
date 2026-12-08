"""Run a Kimi system-prompt revision on the frozen 20-query few-shot cohort."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from hashlib import sha256
import json
import re
from time import perf_counter, sleep

from detector_llm import MODELS, create_client
from run_mysql_llm_pilot import REVISION_OUT, attempt, digest, freeze
from smoke_mysql_llm_v3 import save
from storage import ROOT, Storage


MODEL = next(model for model in MODELS if model["name"] == "kimi31pro")
OUT = ROOT / "results/mysql_llm_v3_kimi20"
LOCAL = ROOT / ".local/mysql_llm_v3/kimi20"
OUT3 = ROOT / "results/mysql_llm_v3_kimi_revision3"
LOCAL3 = ROOT / ".local/mysql_llm_v3/kimi_revision3"
PROMPT3 = ROOT / "docs/prompts/mysql_llm_v3_ru_revision3.md"


def _freeze_manifest(path, manifest):
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != manifest:
            raise ValueError(f"Kimi requests differ from frozen manifest {path}")
    else:
        save(path, manifest)


def _revision_three(baseline, replay):
    archive = json.loads((OUT / "responses.json").read_text(encoding="utf-8"))
    baseline_hash = digest(baseline)
    if archive["manifest_sha256"] != baseline_hash:
        raise ValueError("Archived Kimi responses refer to a different revision-2 manifest")
    receipts = {r["id"]: r for r in archive["records"]}
    if len(receipts) != 20 or len(archive["records"]) != 20 or len(replay) != 20:
        raise ValueError("Expected 20 distinct archived Kimi observations")

    blocks = re.findall(r"^```text\n(.*?)\n```$", PROMPT3.read_text(encoding="utf-8"), re.M | re.S)
    if len(blocks) != 1 or not blocks[0].strip():
        raise ValueError("Expected one nonempty fenced text instruction for revision 3")
    system = blocks[0]
    system_hash = sha256(system.encode("utf-8")).hexdigest()
    if system_hash == baseline["system_sha256"]:
        raise ValueError("Expected a distinct revision-3 system instruction")

    population, requests = [], []
    for member, messages in replay:
        receipt = receipts.get(member["id"], {})
        if any(receipt.get(k) != v for k, v in member.items()) or digest(messages) != member["messages_sha256"]:
            raise ValueError(f"Revision-2 Kimi payload differs for observation {member['id']}")
        old_system_hash = sha256(messages[0]["content"].encode("utf-8")).hexdigest()
        if messages[0]["role"] != "system" or old_system_hash != baseline["system_sha256"]:
            raise ValueError("Revision-2 Kimi system instruction differs from its manifest")
        candidate = [dict(messages[0], content=system), *messages[1:]]
        row = {k: v for k, v in member.items() if k != "mode"}
        row.update(baseline_messages_sha256=member["messages_sha256"], messages_sha256=digest(candidate),
                   messages_tail_sha256=digest(messages[1:]))
        population.append(row)
        requests.append(({**row, "mode": MODEL["name"]}, candidate))
    manifest = dict(baseline, revision="revision_3", records=population, baseline_manifest_sha256=baseline_hash,
                    baseline_system_sha256=baseline["system_sha256"], system_sha256=system_hash)
    _freeze_manifest(OUT3 / "manifest.json", manifest)
    return manifest, requests


def prepare(revision=2):
    if revision not in (2, 3):
        raise ValueError("Kimi prompt revision must be 2 or 3")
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
    if revision == 3 and not path.is_file():
        raise ValueError("The archived Kimi revision-2 manifest is required")
    _freeze_manifest(path, manifest)
    if revision == 3:
        return _revision_three(manifest, replay)
    return manifest, replay


def run(manifest, requests):
    revision_three = manifest.get("revision") == "revision_3"
    local = LOCAL3 if revision_three else LOCAL
    lock = "mysql-v3-kimi-revision3" if revision_three else "mysql-v3-kimi-20"
    local.mkdir(parents=True, exist_ok=True)
    with Storage().connect(autocommit=True) as conn:
        if not conn.execute("SELECT pg_try_advisory_lock(hashtextextended(%s,0)) AS ok",
                            (lock,)).fetchone()["ok"]:
            raise RuntimeError("The Kimi pilot is already running")
        records, new_calls = [], 0
        started = datetime.now(timezone.utc).isoformat()
        begin = perf_counter()
        # Check provider access on the first observation before sending parallel calls.
        waves = [requests[:1], *(requests[i:i+4] for i in range(1, len(requests), 4))]
        with create_client(MODEL) as client, ThreadPoolExecutor(max_workers=4) as pool:
            for wave in waves:
                work = [pool.submit(attempt, client, item, local, MODEL) for item in wave]
                outcomes = [task.result() for task in work]
                records.extend(row for row, _ in outcomes)
                new_calls += sum(sent for _, sent in outcomes)
                print(f"{len(records)}/{len(requests)}: {dict(Counter(row['status'] for row, _ in outcomes))}", flush=True)
                if len(records) < len(requests):
                    denied = [r for r, sent in outcomes if sent and r.get("http_status") in (400, 401, 402, 403, 404, 422)]
                    if denied:
                        raise RuntimeError(f"Provider rejected this configuration: HTTP {denied[0]['http_status']}")
                    waits = [r.get("retry_after_s", 5) for r, sent in outcomes if sent and r.get("http_status") == 429]
                    if waits:
                        if max(waits) > 300:
                            raise RuntimeError("Provider cooldown exceeds five minutes")
                        sleep(max(waits))
        timing_file = local / "timing.json"
        if new_calls or not timing_file.exists():
            save(timing_file, {"started_utc": started, "new_calls": new_calls,
                               "wall_s": round(perf_counter()-begin, 4) if new_calls == len(requests) else None})
        wall_s = json.loads(timing_file.read_text(encoding="utf-8"))["wall_s"]
        if revision_three:
            from report_mysql_llm_models import publish_kimi_revision
            publish_kimi_revision(OUT3, OUT, manifest, records, wall_s)
        else:
            from report_mysql_llm_models import publish_kimi
            publish_kimi(OUT, REVISION_OUT, manifest, records, wall_s)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", type=int, choices=(2, 3), default=2, help="System-prompt revision (default 2)")
    parser.add_argument("--send", action="store_true", help="Send one Kimi request per SQL, without retries")
    args = parser.parse_args()
    manifest, requests = prepare(args.revision)
    if args.send:
        run(manifest, requests)
    else:
        print(f"Verified {len(requests)} frozen few-shot inputs for {MODEL['model']}, revision {args.revision}")
