"""Re-score the original GLM-5.3 cohort after one higher-limit attempt per missing answer."""
from mysql_ml_tuning import atomic_write
from report_mysql_llm_300 import CANDIDATES, verify_manifest, verify_receipt
from report_mysql_llm_models import _index
from report_mysql_llm_pilot import CLASSES, EMPTY, MODES, _number, _score, _table
from report_mysql_llm_prefix import COUNT, DEST
from report_mysql_llm_validation import OUT, enrich, read
from run_mysql_llm_300 import roots
from run_mysql_llm_pilot import digest
from smoke_mysql_llm_v3 import save


MODEL = CANDIDATES["glm53"]
_, ORIGINAL = roots(MODEL["name"])
FOLDER = ORIGINAL / "retry_16384"
LIMIT = 16_384
EXPECTED_MISSES = {"zero_shot": 14, "few_shot": 7}


def metrics(rows):
    raw = _score(rows)
    result = enrich({k: raw[k] for k in ("valid", "correct", "accuracy", "macro_f1", "per_class", "confusion_matrix")})
    result["coverage"] = raw["valid"] / len(rows)
    for label, per_class in result["per_class"].items():
        per_class["valid"] = per_class["support"] - result["confusion_matrix"][label][EMPTY]
        per_class["coverage"] = per_class["valid"] / per_class["support"]
    return result


def rescore(manifest, original_archive, repeats):
    mode, original_hash = manifest["prompt_mode"], digest(manifest)
    if original_archive["manifest_sha256"] != original_hash:
        raise ValueError(f"{mode}: original responses refer to another manifest")
    originals = original_archive["records"]
    for row, member in zip(originals, manifest["records"], strict=True):
        verify_receipt(row, member, MODEL)
    missing = {r["id"] for r in originals if r["status"] != "ok"}
    by_id = _index(repeats)
    if len(missing) != EXPECTED_MISSES[mode] or set(by_id) != missing:
        raise ValueError(f"{mode}: expected one repeat for every original missing label")
    settings = {**manifest["parameters"], "max_tokens": LIMIT}
    for member in manifest["records"]:
        if member["id"] not in missing:
            continue
        row = by_id[member["id"]]
        verify_receipt(row, member, MODEL)
        if (row["original_manifest_sha256"] != original_hash or row["parameters"] != settings or row["timeout_s"] != 420
                or any(row[k] != manifest[k] for k in ("prompt_mode", "model", "provider", "revision"))
                or (row.get("actual_model") and row["actual_model"].removeprefix("hf:") != MODEL["model"].removeprefix("hf:"))
                or (row["status"] == "ok" and (row["finish_reason"] != "stop"
                    or not isinstance(row.get("reason"), str) or not row["reason"].strip()))):
            raise ValueError(f"{mode}: unexpected retry settings or result for ID {row['id']}")
    scored = [by_id.get(r["id"], r) for r in originals]
    return {
        "original_manifest_sha256": original_hash, "before": metrics(originals), "after": metrics(scored),
        "original_calls": len(originals), "retry_calls": len(repeats), "all_calls": len(originals) + len(repeats),
        "original_usage": _score(originals)["tokens"], "retry_usage": _score(repeats)["tokens"],
        "all_usage": _score(originals + repeats)["tokens"],
        "retry_correct": sum(r["status"] == "ok" and r["label"] == r["expected"] for r in repeats),
        "retry_valid": sum(r["status"] == "ok" for r in repeats),
        "remaining_missing_ids": [r["id"] for r in scored if r["status"] != "ok"],
        "receipts": [{k: r.get(k) for k in ("id", "expected", "label", "status", "finish_reason", "elapsed_s")}
                     for r in sorted(repeats, key=lambda row: row["id"])],
    }


def render(summary):
    runs = summary["runs"]
    quality, usage = [], []
    for mode, run in runs.items():
        for step, caption in (("before", "исходно"), ("after", "с повторами")):
            s = run[step]
            quality.append([mode.replace("_", "-"), caption, f"{s['valid']}/{COUNT}", f"{s['correct']}/{COUNT}",
                            *[_number(s[k], 4) for k in ("accuracy", "macro_f1", "weighted_f1", "legit_fpr")]])
        usage.append([mode.replace("_", "-"), run["retry_calls"], run["retry_valid"], run["retry_correct"],
                      run["retry_usage"]["total_tokens"], run["all_calls"], run["all_usage"]["total_tokens"],
                      run["all_usage"]["total_tokens_calls"]])
    return "\n\n".join([
        "# GLM-5.3 после повторной классификации пропущенных SQL",
        "Для исходных пропусков лимит увеличен с 8 192 до 16 384 выходных токенов. "
        "Тайм-аут клиента для повторной попытки — 420 секунд. "
        "Zero-shot и few-shot проверены на тех же 300 SQL в каждом режиме. "
        "Каждому SQL соответствует один итоговый прогноз. Повторный пропуск входит в знаменатель как ошибка.",
        _table(["Режим", "Вариант", "Принято меток", "Верно", "Accuracy", "Macro-F1", "Weighted-F1", "FPR на legit"], quality),
        "## F1 по пяти классам",
        _table(["Класс", "SQL", "Zero-shot до", "Zero-shot после", "Few-shot до", "Few-shot после"],
               [[c, runs["zero_shot"]["after"]["per_class"][c]["support"],
                 *[_number(runs[m][stage]["per_class"][c]["f1"], 4) for m in MODES for stage in ("before", "after")]]
                for c in CLASSES]),
        "## Расход с учётом первичных попыток",
        _table(["Режим", "Повторов", "Принято при повторе", "Верно при повторе", "Токенов на повторы",
                "Всего вызовов", "Известный расход токенов", "Вызовов с данными о расходе"], usage),
        "По каждому классу в [summary.json](summary.json) доступны покрытие, precision, recall, F1, FPR и матрицы ошибок. "
        "[Исходная проверка](../README.md) · [Ответы zero-shot](zero_shot/responses.json) · "
        "[Ответы few-shot](few_shot/responses.json)",
        "Для воспроизведения пересчёта по сохранённым ответам выполните `python src/report_mysql_glm_retries.py`.",
    ]) + "\n"


def main():
    selection = read(DEST / "selection.json")
    runs = {}
    for mode in MODES:
        folder = ORIGINAL / mode
        manifest = read(folder / "manifest.json")
        reference = OUT / mode if mode == "zero_shot" else OUT
        verify_manifest(manifest, read(reference / "manifest.json"), selection, MODEL, mode)
        runs[mode] = rescore(manifest, read(folder / "responses.json"), read(FOLDER / mode / "responses.json")["records"])
    result = {"release": selection["release"], "split": selection["split"], "rows_per_mode": COUNT,
              "subset_sql_sha256": selection["subset_sql_sha256"], "retry_limit": LIMIT, "runs": runs}
    save(FOLDER / "summary.json", result)
    atomic_write(FOLDER / "README.md", render(result).encode())


if __name__ == "__main__":
    main()
