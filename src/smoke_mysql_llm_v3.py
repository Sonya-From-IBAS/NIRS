"""Send four independent train SQLs once, concurrently, to the project LLM."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from hashlib import sha256
import json
import re
from threading import Barrier
from time import perf_counter

from detector_llm import MODELS, _unique_object, create_client
from mysql_ml_data import BALANCED_RELEASE, TARGET_CLASSES, _aligned_partition, _check_release
from mysql_ml_tuning import atomic_write
from storage import ROOT, Storage


MODEL = next(m for m in MODELS if m["name"] == "gptoss120")
PROMPT_DOC = ROOT / "docs/prompts/mysql_llm_v3_ru.md"
FILES = ROOT / ".local/mysql_llm_v3/smoke_four"
OUTPUT = ROOT / "results/mysql_llm_v3_smoke/four_concurrent.json"
# Fixed before any calls. Only synthetic train statements, outside demonstration groups.
IDS = (
    "2f81b16db7f6f4b4233b8aaa4ffa110b8174c7a4671563ea2ffb9e3015e624a2",
    "64890d12ce7eb2d2e6cb0c22852b2b0f9eb1e35fddc8dd417ad28a9c0387f86b",
    "980262c4e8f103d80348070baba1251a0bed192016995f9585fe1be04534c779",
    "1881c3884fc1ec35ae5f169612fef68acc9c9155a9ef129ebccbe9c1e5574ff2",
)


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write(path, (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode())


def prepare():
    doc = PROMPT_DOC.read_text(encoding="utf-8")
    system, = re.findall(r"^```text\n(.*?)\n```$", doc, re.M | re.S)
    shots = set(re.findall(r"^\| `([a-f0-9]{64})` \|", doc, re.M))
    with Storage().connect() as con:
        _check_release(con)
        train = _aligned_partition(con, "train")
    indexed = {label["sql_sha256"]: (row["sql_text"], label)
               for row, label in zip(train.inputs, train.labels, strict=True)}
    if len(shots) != 5:
        raise ValueError("Expected five train demonstrations")
    excluded = {indexed[key][1]["group_id"] for key in shots}
    samples = []
    for i, key in enumerate(IDS, 1):
        sql, label = indexed[key]
        group = label["group_id"]
        if (group in excluded or group.split("/")[0] not in {"privilege", "obfuscated", "exfiltration"}
                or sha256(sql.encode()).hexdigest() != key):
            raise ValueError("Unexpected smoke input provenance")
        samples.append({"id": i, "sql": sql, "sql_sha256": key, "expected": label["target_class"]})
    return system, samples


def classify_once(client, messages, model=MODEL):
    """Time one five-class API request with the configured model and validate its JSON."""
    start = perf_counter()
    result = {}
    try:
        response = client.chat.completions.create(model=model["model"], messages=messages, **model["parameters"])
    except Exception as exc:
        result.update(status="api_error", error_type=type(exc).__name__, http_status=getattr(exc, "status_code", None))
        headers = getattr(getattr(exc, "response", None), "headers", {})
        try:
            result["retry_after_s"] = max(0, float(headers["retry-after"]))
        except (KeyError, TypeError, ValueError):
            pass
    else:
        result["actual_model"] = response.model
        result["usage"] = response.usage.model_dump(exclude_none=True) if response.usage else None
        try:
            choice, = response.choices
            result.update(finish_reason=choice.finish_reason, content=choice.message.content)
            answer = json.loads(choice.message.content, object_pairs_hook=_unique_object)
            if (choice.finish_reason != "stop" or not isinstance(answer, dict)
                    or set(answer) != {"label", "reason"} or answer["label"] not in TARGET_CLASSES
                    or not isinstance(answer["reason"], str) or not answer["reason"].strip()):
                raise ValueError("Invalid answer")
            result.update(status="ok", label=answer["label"], reason=answer["reason"])
        except (ValueError, TypeError):
            result["status"] = "invalid_response"
    result["elapsed_s"] = round(perf_counter() - start, 4)
    return result


def attempt(client, system, sample, gate, clock):
    messages = [{"role": "system", "content": system},
                {"role": "user", "content": json.dumps({"sql": sample["sql"]}, ensure_ascii=False)}]
    gate.wait()
    start = perf_counter()
    result = {**sample, **classify_once(client, messages), "start_s": round(start - clock, 4),
              "completed_s": round(perf_counter() - clock, 4)}
    save(FILES / f"response-{sample['id']}.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--send", action="store_true", help="Make exactly four attempts with SDK retries disabled")
    args = parser.parse_args()
    system, samples = prepare()
    if not args.send:
        print(json.dumps(samples, ensure_ascii=False, indent=2))
        return
    with create_client(MODEL) as client:
        FILES.mkdir(parents=True, exist_ok=True)
        # Exclusive receipt prevents accidental extra calls after a crash or a second launch.
        with (FILES / "reservation.json").open("x", encoding="utf-8") as file:
            json.dump({"model": MODEL["model"], "ids": IDS, "attempt_cap": 4,
                       "system": system, "parameters": MODEL["parameters"]}, file, ensure_ascii=False)
        gate = Barrier(4)
        began = datetime.now(timezone.utc).isoformat()
        clock = perf_counter()
        with ThreadPoolExecutor(max_workers=4) as pool:
            futures = [pool.submit(attempt, client, system, s, gate, clock) for s in samples]
            results = [f.result() for f in futures]
    ordered = sorted(results, key=lambda x: x["completed_s"])
    report = {"release": BALANCED_RELEASE, "split": "train", "scope": "four-call smoke, zero-shot",
              "provider": MODEL["provider"], "model": MODEL["model"], "parameters": MODEL["parameters"],
              "started_utc": began, "attempts": len(results), "concurrency": 4, "sdk_retries": 0,
              "prompt_sha256": sha256(system.encode()).hexdigest(),
              "completion_order": [r["id"] for r in ordered],
              "wall_seconds_to_last_response": ordered[-1]["completed_s"], "responses": results}
    save(OUTPUT, report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
