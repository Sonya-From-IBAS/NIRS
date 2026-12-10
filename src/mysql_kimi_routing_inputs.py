"""Prepare paired Kimi prompts on distinct routed MySQL training groups."""

import csv
import gzip
import json
from collections import Counter
from hashlib import sha256

from evaluate_mysql_routing import OUT as ROUTING_DIR, PREDICTIONS, REFERENCE_BUDGET
from mysql_llm_pilot_inputs import messages_for
from mysql_llm_validation_inputs import BUNDLE, _bundle_rows, _pilot_prompt
from mysql_ml_data import BALANCED_RELEASE, BUNDLE_SHA256, TARGET_VERSION
from mysql_ml_evaluation import CLASSES
from mysql_routing_thresholds import route
from run_mysql_llm_kimi import MODEL
from run_mysql_llm_pilot import digest
from smoke_mysql_llm_v3 import IDS as SMOKE_IDS
from storage import ROOT, file_hash
from train_mysql_five_class import OUT as ML_DIR


VARIANTS = ("sql_only", "with_candidates")
CLASS_QUOTAS = {"legit": 6, "sqli": 6, "privilege": 0, "exfiltration": 7, "obfuscated": 6}
SEED = "mysql-sql-only-v3/kimi-routed-few-shot/v1"
CASE_QUOTAS = (("truth_outside_top2", 2), ("second_is_truth", 2), ("ml_correct", 1))
PAST_PILOTS = ("pilot20", "revisions20", "kimi20", "kimi_revision3")
CANDIDATE_INSTRUCTION = (
    "Два класса ниже предложила ML-модель. Это подсказка. Проверь её по самому SQL и выбери "
    "любой из пяти классов по системной инструкции. Кратко обоснуй ответ признаком в SQL."
)


def _excluded_groups(train, shots):
    used = {train[key]["group_id"] for key in SMOKE_IDS}
    used.update(row["group_id"] for row in shots)
    for folder in PAST_PILOTS:
        manifest = json.loads((ROOT / "results" / f"mysql_llm_v3_{folder}" / "manifest.json").read_bytes())
        for field in ("records", "demonstrations"):
            for row in manifest[field]:
                group = train[row["sql_sha256"]]["group_id"]
                if group != row["group_id"]:
                    raise ValueError(f"Archived group differs from training release in {folder}")
                used.add(group)
    return used


def _ml_case(target, candidates):
    if target == candidates[0]:
        return "ml_correct"
    if target == candidates[1]:
        return "second_is_truth"
    return "truth_outside_top2"


def _eligible(train, policy, training_rows):
    rows = []
    seen = set()
    with gzip.open(PREDICTIONS, "rt", encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["split"] != "out_of_fold" or row["model"] != "linear_svc":
                continue
            key = row["sql_sha256"]
            original = train[key]
            candidates = [row["predicted"], row["second_class"]]
            if (key in seen or row["group_id"] != original["group_id"] or row["target_class"] != original["target_class"]
                    or not row["fold"] or len(set(candidates)) != 2 or any(c not in CLASSES for c in candidates)):
                raise ValueError("A routed input differs from its frozen training prediction")
            seen.add(key)
            if route(policy, row):
                rows.append({"sql_sha256": key, "group_id": row["group_id"], "expected": row["target_class"],
                             "fold": int(row["fold"]), "candidates": candidates, "route_selected": True,
                             "ml_case": _ml_case(row["target_class"], candidates)})
    if len(seen) != training_rows or len(rows) != policy["routed_rows"]:
        raise ValueError("The training population or its reported routes differ from the frozen threshold")
    return rows


def _rank(row, purpose):
    return sha256(f"{SEED}/{purpose}/{row['sql_sha256']}".encode()).hexdigest()


def _take(rows, used, quota):
    picked = []
    for row in rows:
        if len(picked) == quota:
            break
        if row["group_id"] not in used:
            picked.append(row)
            used.add(row["group_id"])
    return picked


def _select(rows, used):
    routed = {label: sorted((row for row in rows if row["expected"] == label and row["group_id"] not in used),
                            key=lambda row: _rank(row, "selection")) for label in CLASSES}
    available = {label: len({row["group_id"] for row in group}) for label, group in routed.items()}
    if available["privilege"]:
        raise ValueError("Privilege unexpectedly has available routed cases")
    selected = []
    for label in sorted(CLASSES, key=available.__getitem__):
        quota = CLASS_QUOTAS[label]
        if not quota:
            continue
        chosen = []
        for case, case_quota in CASE_QUOTAS:
            chosen.extend(_take((row for row in routed[label] if row["ml_case"] == case), used, case_quota))
        chosen.extend(_take(routed[label], used, quota - len(chosen)))
        selected.extend(chosen)
    if len(selected) < sum(CLASS_QUOTAS.values()):
        # If exclusion leaves a sparse class, share the remaining spots across populated classes.
        counts = Counter(row["expected"] for row in selected)
        remaining = sum(CLASS_QUOTAS.values()) - len(selected)
        for _ in range(remaining):
            for label in sorted(CLASSES, key=lambda c: (counts[c], c)):
                next_rows = _take(routed[label], used, 1)
                if next_rows:
                    selected.extend(next_rows)
                    counts[label] += 1
                    break
            else:
                raise ValueError("Not enough distinct routed training groups for the paired pilot")
    return sorted(selected, key=lambda row: _rank(row, "order")), available


def prepare_routing_prompt_inputs():
    """Return a metadata manifest and per-variant lists of (metadata, messages)."""
    route_manifest = json.loads((ROUTING_DIR / "summary.json").read_bytes())
    ml_manifest = json.loads((ML_DIR / "summary.json").read_bytes())
    model_spec = route_manifest["models"]["linear_svc"]
    policy = model_spec["budgets"][str(REFERENCE_BUDGET)]["policy"]
    if (route_manifest["release"] != BALANCED_RELEASE or ml_manifest["target_version"] != TARGET_VERSION
            or model_spec["artifact_sha256"] != ml_manifest["models"]["linear_svc"]["artifact"]["sha256"]
            or file_hash(PREDICTIONS) != route_manifest["prediction_sha256"]):
        raise ValueError("The stored predictions differ from the selected routing experiment")
    train = {row["sql_sha256"]: row for row in _bundle_rows(BUNDLE) if row["split"] == "train"}
    pilot, system, shots = _pilot_prompt(train)
    used = _excluded_groups(train, shots)
    excluded_count = len(used)
    eligible = _eligible(train, policy, route_manifest["training_rows"])
    sample, available = _select(eligible, used)
    records, requests = [], {variant: [] for variant in VARIANTS}
    for index, row in enumerate(sample, start=1):
        sql = train[row["sql_sha256"]]["sql_text"]
        if sha256(sql.encode()).hexdigest() != row["sql_sha256"]:
            raise ValueError("Selected SQL differs from the frozen SQL fingerprint")
        baseline = messages_for(system, shots, sql, "few_shot")
        payload = {"sql": sql, "ml_candidates": row["candidates"], "candidate_instruction": CANDIDATE_INSTRUCTION}
        treatment = [*baseline[:-1], {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}]
        fields = ("sql_sha256", "group_id", "expected", "fold", "candidates", "route_selected", "ml_case")
        member = {"id": index, **{key: row[key] for key in fields}}
        hashes = {}
        for variant, messages in zip(VARIANTS, (baseline, treatment), strict=True):
            hashes[variant] = digest(messages)
            requests[variant].append(({**member, "mode": MODEL["name"], "variant": variant,
                                       "messages_sha256": hashes[variant]}, messages))
        records.append(dict(member, messages_sha256=hashes))
    manifest = {key: pilot[key] for key in ("release", "revision", "model", "provider", "parameters", "prompt_mode",
                                           "system_sha256", "demonstrations", "classes", "max_concurrency", "sdk_retries")}
    counts = Counter(row["expected"] for row in records)
    manifest.update(split="train", bundle_sha256=BUNDLE_SHA256, target_version=TARGET_VERSION, seed=SEED,
                    variants=list(VARIANTS), modes=list(VARIANTS), rows=len(records),
                    attempt_cap=len(records) * len(VARIANTS), threshold_reference_budget=REFERENCE_BUDGET,
                    threshold_policy=policy, linear_svc_sha256=model_spec["artifact_sha256"],
                    oof_predictions_sha256=route_manifest["prediction_sha256"], excluded_groups=excluded_count,
                    candidate_instruction=CANDIDATE_INSTRUCTION, case_counts=dict(Counter(r["ml_case"] for r in records)),
                    class_counts={label: counts[label] for label in CLASSES}, available_groups_by_class=available,
                    routed_rows=sum(r["route_selected"] for r in records), records=records)
    return manifest, requests
