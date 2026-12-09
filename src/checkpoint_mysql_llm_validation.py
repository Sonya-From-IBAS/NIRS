"""Archive original receipts after the validation runner has stopped and its in-flight calls have finished."""
import argparse
from collections import Counter
import json

from report_mysql_llm_validation import token_detail
from run_mysql_llm_validation import LOCAL, MODEL, OUT, digest, save


FIELDS = ("id", "sql_sha256", "messages_sha256", "group_id", "expected", "actual_model",
          "status", "label", "finish_reason", "elapsed_s", "usage", "http_status", "error_type", "retry_after_s")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def checkpoint(mode, stopped_on, local_root=LOCAL, out_root=OUT, *, model=MODEL):
    if mode not in ("zero_shot", "few_shot"):
        raise ValueError(f"Unknown validation mode {mode}")
    few_subdir = "" if model["name"] == MODEL["name"] else "few_shot"
    subdir = few_subdir if mode == "few_shot" else "zero_shot"
    local, out = local_root / subdir, out_root / subdir
    manifest = read(out / "manifest.json")
    manifest_hash = digest(manifest)
    if (manifest["prompt_mode"] != mode or manifest["model"] != model["model"]
            or read(local / "start.json")["manifest_sha256"] != manifest_hash):
        raise ValueError("Saved run and manifest must match the selected mode and model")

    members = manifest["records"]
    model_name = model["name"]
    stems = {p.stem for ext in ("json", "reserved") for p in local.glob(f"*-{model_name}.{ext}")}
    count = len(stems)
    if (count > len(members) or stems != {f"{i:02d}-{model_name}" for i in range(1, count + 1)}
            or not 1 <= stopped_on <= count):
        raise ValueError("Expected contiguous original attempts including the reported STOP ID")
    rows = []
    for i, member in enumerate(members[:count], 1):
        stem = f"{i:02d}-{model_name}"
        reservation, receipt = local / (stem + ".reserved"), local / (stem + ".json")
        if (member["id"] != i or not reservation.is_file() or not receipt.is_file()
                or reservation.read_text(encoding="ascii") != member["messages_sha256"]):
            raise ValueError(f"Missing or mismatched reservation/receipt pair for ID {i}")
        row = read(receipt)
        if row.get("mode") != model_name or any(k not in row or row[k] != v for k, v in member.items()):
            raise ValueError(f"Original receipt differs from the frozen request for ID {i}")
        if (row["status"] not in ("ok", "invalid_response", "api_error")
                or (row["status"] == "ok" and (row.get("label") not in manifest["classes"]
                    or (row.get("actual_model") or "").removeprefix("hf:") != model["model"].removeprefix("hf:")))):
            raise ValueError(f"Unrecognized status, label or model for ID {i}")
        if i == stopped_on:
            if row["status"] == "ok":
                raise ValueError(f"Reported STOP ID {i} has a valid receipt")
            usage = row.get("usage") or {}
            stop = {
                "id": i, "finish_reason": row.get("finish_reason"), "final_content_present": bool(row.get("content")),
                "max_tokens": manifest["parameters"]["max_tokens"], "completion_tokens": usage.get("completion_tokens"),
                "reasoning_tokens": token_detail(usage, "completion_tokens_details", "reasoning_tokens"),
            }
            stop.update({k: row[k] for k in ("http_status", "error_type") if k in row})
        rows.append({k: row[k] for k in FIELDS if k in row})

    tokens = [(r.get("usage") or {}).get("total_tokens") for r in rows]
    snapshot = {
        "run": "stopped", "mode": mode, "manifest_sha256": manifest_hash, "attempted": count,
        "planned": len(members), "statuses": dict(Counter(r["status"] for r in rows)),
        "correct": sum(r["status"] == "ok" and r["label"] == r["expected"] for r in rows),
        "next_unsent_id": members[count]["id"] if count < len(members) else None,
        "few_shot_attempted": len(list((local_root / few_subdir).glob(f"*-{model_name}.reserved"))),
        "stopped_on": stop, "total_tokens": sum(tokens) if all(t is not None for t in tokens) else None,
        "records": rows,
    }
    path = out / f"stopped_at_{stopped_on:03d}.json"
    if path.exists():
        if read(path) != snapshot:
            raise ValueError(f"Existing checkpoint differs at {path}")
    else:
        save(path, snapshot)
    return path


if __name__ == "__main__":
    from run_mysql_llm_300 import CANDIDATES, roots

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=(MODEL["name"], *CANDIDATES), default=MODEL["name"])
    parser.add_argument("--mode", choices=("zero_shot", "few_shot"), required=True)
    parser.add_argument("--stopped-on", type=int, required=True, help="ID identified in the runner STOP line")
    args = parser.parse_args()
    if args.model in CANDIDATES:
        print(checkpoint(args.mode, args.stopped_on, *roots(args.model), model=CANDIDATES[args.model]))
    else:
        print(checkpoint(args.mode, args.stopped_on))
