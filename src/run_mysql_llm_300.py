"""Compare another Synthetic model on the first 300 frozen Kimi validation messages."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from detector_llm import MODELS
from mysql_llm_validation_inputs import OUT as KIMI_500, prepare_validation_inputs
from prepare_mysql_llm_validation import fingerprint
from run_mysql_llm_kimi import _freeze_manifest
from run_mysql_llm_pilot import MODES, digest
from run_mysql_llm_validation import LENGTH_CONTINUATION_MODELS, confirmed_prefix, run_validation
from storage import ROOT


COUNT = 300
SELECTION = ROOT / "results/mysql_llm_v3_kimi300/selection.json"
CANDIDATES = {m["name"]: m for m in MODELS if m["name"] in ("gptoss120", "glm53", "qwen38")}


def roots(model_name):
    return (ROOT / ".local/mysql_llm_v3" / f"{model_name}_300",
            ROOT / "results" / f"mysql_llm_v3_{model_name}_300")


def prefix_inputs(reference, original_requests, selection, model):
    members = reference["records"][:COUNT]
    ids = [row["sql_sha256"] for row in members]
    if (selection["rows"] != COUNT or selection["sql_sha256"] != ids
            or [row["id"] for row in members] != list(range(1, COUNT + 1))
            or selection["subset_sql_sha256"] != fingerprint(ids)
            or selection["ordered_sql_sha256"] != sha256("\n".join(ids).encode()).hexdigest()
            or selection["classes"] != Counter(row["expected"] for row in members)
            or selection["groups"] != len({row["group_id"] for row in members})
            or selection["sqli_groups"] != len({row["group_id"] for row in members if row["expected"] == "sqli"})
            or selection["source_selection_sha256"] != reference["selection_manifest_sha256"]
            or any(selection[k] != reference[k] for k in ("release", "split", "parent_sql_sha256"))):
        raise ValueError("The published 300 SQL differ from the original validation prefix")
    requests = []
    for member, (meta, messages) in zip(members, original_requests[:COUNT], strict=True):
        if (any(meta[k] != v for k, v in member.items())
                or digest(messages) != member["messages_sha256"]):
            raise ValueError(f"Messages differ from the frozen prompt for ID {member['id']}")
        requests.append(({**member, "mode": model["name"]}, messages))
    manifest = dict(reference, records=members, rows=COUNT, attempt_cap=COUNT,
                    class_counts=selection["classes"], groups=selection["groups"], sqli_groups=selection["sqli_groups"],
                    subset_sql_sha256=selection["subset_sql_sha256"], selection_manifest_sha256=digest(selection),
                    reference_manifest_sha256=digest(reference), model=model["model"], provider=model["provider"],
                    parameters=model["parameters"], base_url=model["base_url"], timeout_s=model.get("timeout_s", 90))
    return manifest, requests


def prepare(model, mode, selection, out):
    reference_path = (KIMI_500 if mode == "few_shot" else KIMI_500 / mode) / "manifest.json"
    archived = json.loads(reference_path.read_text(encoding="utf-8"))
    reference, original = prepare_validation_inputs(mode)
    if reference != archived:
        raise ValueError(f"Reconstructed {mode} differs from the Kimi archive")
    manifest, requests = prefix_inputs(reference, original, selection, model)
    _freeze_manifest(out / mode / "manifest.json", manifest)
    return manifest, requests


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=tuple(CANDIDATES), required=True)
    parser.add_argument("--resume-zero-checkpoint", type=Path, help="Reviewed original zero-shot receipts to retain")
    parser.add_argument("--resume-few-checkpoint", type=Path, help="Reviewed original few-shot receipts to retain")
    parser.add_argument("--continue-on-length", action="store_true",
                        help="Keep a token-limit outcome as a missing label and continue")
    parser.add_argument("--continue-on-empty", action="store_true",
                        help="Keep a completed Qwen call with empty final content as a missing label")
    parser.add_argument("--send", action="store_true", help="Up to 300 zero-shot then 300 few-shot API calls")
    args = parser.parse_args()
    if args.continue_on_length and args.model not in LENGTH_CONTINUATION_MODELS:
        parser.error(f"--continue-on-length is not configured for {args.model}")
    if args.continue_on_empty and args.model != "qwen38":
        parser.error("--continue-on-empty requires --model qwen38")
    model = CANDIDATES[args.model]
    local, out = roots(args.model)
    selection = json.loads(SELECTION.read_text(encoding="utf-8"))
    prepared = [prepare(model, mode, selection, out) for mode in MODES]
    checkpoints = {"zero_shot": args.resume_zero_checkpoint, "few_shot": args.resume_few_checkpoint}
    for manifest, _ in prepared:
        mode = manifest["prompt_mode"]
        if checkpoints[mode]:
            attempted, valid = confirmed_prefix(manifest, checkpoints[mode], local / mode, model=model)
            print(f"Verified {mode} checkpoint: {attempted} retained, {valid} valid, next ID {attempted + 1}",
                  flush=True)
    for manifest, requests in prepared:
        mode = manifest["prompt_mode"]
        print(f"Verified {len(requests)} {mode} inputs for {model['model']}", flush=True)
        if args.send:
            run_validation(manifest, requests, model=model, expected_rows=COUNT, local=local / mode,
                           out=out / mode, lock_dir=local, checkpoint=checkpoints[mode],
                           continue_on_length=args.continue_on_length, continue_on_empty=args.continue_on_empty)


if __name__ == "__main__":
    main()
