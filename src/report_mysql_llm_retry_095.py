"""Re-score the frozen 300-SQL cohort with one higher-budget zero-shot retry at ID 95."""
from report_mysql_llm_pilot import CLASSES, _number, _score, _table
from report_mysql_llm_prefix import COUNT, DEST, FEW, ZERO, build_summary
from report_mysql_llm_validation import OUT, SUBSET_DIR, align, enrich, read
from mysql_ml_tuning import atomic_write
from smoke_mysql_llm_v3 import save


FOLDER = DEST / "retry_095"
TARGET = 95


def rescore(retry):
    baseline = build_summary()
    folder = OUT / ZERO
    manifest = read(folder / "manifest.json")
    original = align(read(SUBSET_DIR / "validation_500.json"), manifest, read(folder / "responses.json"), mode=ZERO)[:COUNT]
    reference = original[TARGET - 1]
    if (baseline["kimi_runs"][ZERO]["missing_label_ids"] != [TARGET] or reference["id"] != TARGET
            or reference["finish_reason"] != "length"):
        raise ValueError("Expected the single original zero-shot omission at ID 95")
    if (any(retry[k] != reference[k] for k in ("id", "expected", "group_id", "sql_sha256", "messages_sha256"))
            or any(retry[k] != manifest[k] for k in ("model", "provider", "revision", "prompt_mode"))
            or retry["original_manifest_sha256"] != baseline["parent_manifest_sha256"][ZERO]
            or retry["parameters"] != {**manifest["parameters"], "max_tokens": 8192}):
        raise ValueError("Retry differs from the original query, prompt, model or approved settings")
    if retry["status"] == "ok" and (
        retry["actual_model"].removeprefix("hf:") != manifest["model"].removeprefix("hf:")
        or retry["finish_reason"] != "stop" or retry["label"] not in CLASSES
        or not isinstance(retry["reason"], str) or not retry["reason"].strip()
    ):
        raise ValueError("Retry lacks a valid response from the requested model")
    original[TARGET - 1] = retry
    raw = _score(original)
    updated = enrich({k: raw[k] for k in ("correct", "accuracy", "macro_f1", "per_class", "confusion_matrix")})
    methods = {ZERO: baseline["methods"][ZERO], "zero_shot_with_retry": updated, FEW: baseline["methods"][FEW]}
    valid = {ZERO: baseline["kimi_runs"][ZERO]["valid"], "zero_shot_with_retry": raw["valid"],
             FEW: baseline["kimi_runs"][FEW]["valid"]}
    original_usage = baseline["kimi_runs"][ZERO]["tokens"]
    retry_usage = retry.get("usage") or {}
    totals = {k: original_usage[k] + retry_usage[k] if retry_usage.get(k) is not None else None
              for k in ("prompt_tokens", "completion_tokens", "total_tokens")}
    return {
        "release": baseline["release"], "split": baseline["split"], "rows": COUNT,
        "subset_sql_sha256": baseline["subset_sql_sha256"], "parent_manifest_sha256": baseline["parent_manifest_sha256"],
        "retry": {k: retry.get(k) for k in ("id", "expected", "label", "status", "finish_reason", "elapsed_s")},
        "valid_labels": valid, "methods": methods, "original_calls": COUNT, "new_calls": 1,
        "zero_shot_calls_with_retry": COUNT + 1, "original_zero_shot_tokens": original_usage["total_tokens"],
        "retry_tokens": retry_usage.get("total_tokens"), "zero_shot_usage_with_retry": totals,
    }


def render(summary):
    names = {ZERO: "Zero-shot, первая попытка", "zero_shot_with_retry": "Zero-shot с повтором № 95",
             FEW: "Few-shot, контроль"}
    row = summary["retry"]
    result = f"метка `{row['label']}`" if row["status"] == "ok" else f"статус `{row['status']}`"
    table = _table(["Вариант", "Метки", "Верно", "Accuracy", "Macro-F1", "Weighted-F1", "FPR на legit"],
                   [[names[key], f"{summary['valid_labels'][key]}/{COUNT}", f"{s['correct']}/{COUNT}",
                     *[_number(s[k], 4) for k in ("accuracy", "macro_f1", "weighted_f1", "legit_fpr")]]
                    for key, s in summary["methods"].items()])
    return "\n\n".join([
        "# Kimi zero-shot с повтором запроса № 95",
        f"На тех же 300 SQL пересчитан результат с одной дополнительной попыткой. "
        f"На № 95 увеличен лимит выхода с 4 096 до 8 192 токенов. Фактический результат — {result}, "
        f"эталон — `{row['expected']}`. [Квитанция повтора](receipt.json)",
        table,
        f"На 300 SQL в варианте zero-shot с повтором пришлось 301 обращение к API. "
        f"На исходный прогон пришлось {summary['original_zero_shot_tokens']} токенов, "
        f"на дополнительную попытку — {summary['retry_tokens']}. "
        f"Суммарный расход — {summary['zero_shot_usage_with_retry']['total_tokens']} токенов. "
        "Более ранняя диагностическая попытка учитывается в отдельном эксперименте.",
        "Все показатели качества рассчитаны по одному итоговому прогнозу на каждый SQL. "
        "Матрицы ошибок и показатели по каждому классу приведены в [summary.json](summary.json). "
        "[Исходная оценка на 300 SQL](../README.md)",
        "Пересчёт по сохранённой квитанции выполняется командой `python src/report_mysql_llm_retry_095.py`.",
    ]) + "\n"


if __name__ == "__main__":
    result = rescore(read(FOLDER / "receipt.json"))
    save(FOLDER / "summary.json", result)
    atomic_write(FOLDER / "README.md", render(result).encode())
