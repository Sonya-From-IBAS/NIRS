"""Compare saved Kimi responses and fresh local predictions for validation IDs 1–300."""
from collections import Counter
import json

from mysql_ml_evaluation import class_metrics
from mysql_ml_pipeline import MODELS
from mysql_ml_tuning import atomic_write
from prepare_mysql_llm_validation import fingerprint
from report_mysql_llm_paired_validation import FEW, METHOD_NAMES, ZERO, check_manifests, paired_results
from report_mysql_llm_pilot import CLASSES, EMPTY, MODES, _number, _score, _table
from report_mysql_llm_validation import (OUT, SUBSET_DIR, align, confusion_plot, enrich, paired,
                                        read, reported_charges, token_details)
from run_mysql_llm_pilot import digest


COUNT = 300
DEST = OUT.with_name("mysql_llm_v3_kimi300")
LOCAL_METHODS = (*MODELS, "regex")


def local_labels(local, timing, reference, release):
    rows = local["records"]
    keys = ("id", "sql_sha256", "expected", "group_id")
    if local["release"] != release or local["split"] != "validation" or len(rows) != len(reference):
        raise ValueError("Local predictions do not cover the validation prefix")
    for row, expected in zip(rows, reference, strict=True):
        if any(row[k] != expected[k] for k in keys):
            raise ValueError(f"Local observation differs from the frozen ID {expected['id']}")
    if (timing["release"] != release or timing["split"] != "validation" or timing["rows"] != len(rows)
            or timing["population_sha256"] != fingerprint([r["sql_sha256"] for r in reference])
            or set(timing["methods"]) != set(LOCAL_METHODS) or timing["passes"] <= 0
            or any(t["calls"] != len(rows) * timing["passes"] for t in timing["methods"].values())):
        raise ValueError("Local timings do not match the validation prefix")
    return {method: [r[method] for r in rows] for method in LOCAL_METHODS}


def score_local(truth, labels):
    score = class_metrics(truth, labels)
    score["confusion_matrix"] = {
        label: {**dict(zip(CLASSES, counts, strict=True)), EMPTY: 0}
        for label, counts in zip(CLASSES, score["confusion_matrix"], strict=True)
    }
    return enrich(score)


def build_summary():
    subset = read(SUBSET_DIR / "validation_500.json")
    paths = {ZERO: OUT / ZERO, FEW: OUT}
    manifests = {m: read(path / "manifest.json") for m, path in paths.items()}
    check_manifests(subset, manifests)
    rows = {}
    for mode, path in paths.items():
        archived = read(path / "responses.json")
        rows[mode] = align(subset, manifests[mode], archived, mode=mode)[:COUNT]
        model = manifests[mode]["model"].removeprefix("hf:")
        for row in rows[mode]:
            if (row["status"] == "ok" or row.get("actual_model")) and (
                    row.get("actual_model") or "").removeprefix("hf:") != model:
                raise ValueError(f"Unexpected model in {mode} at ID {row['id']}")
    reference = rows[FEW]
    ids = [r["sql_sha256"] for r in reference]
    truth = [r["expected"] for r in reference]
    selection = read(DEST / "selection.json")
    groups = len({r["group_id"] for r in reference})
    if (selection["sql_sha256"] != ids or selection["rows"] != COUNT
            or selection["groups"] != groups or selection["classes"] != Counter(truth)
            or selection["subset_sql_sha256"] != fingerprint(ids)
            or selection["source_selection_sha256"] != digest(subset)
            or any(selection[k] != subset[k] for k in ("release", "split"))):
        raise ValueError("Selection differs from the ordered prefix of the 500-query run")
    timing = read(DEST / "local_timing.json")
    predictions = local_labels(read(DEST / "local_predictions.json"), timing, reference, subset["release"])
    methods, runs, comparisons = {}, {}, {}
    for mode in MODES:
        raw = _score(rows[mode])
        methods[mode] = enrich({k: raw[k] for k in ("correct", "accuracy", "macro_f1", "per_class", "confusion_matrix")})
        runs[mode] = {k: raw[k] for k in ("attempts", "valid", "status_counts", "tokens", "latency_s",
                                          "all_latency_s", "failed_latency_s")}
        runs[mode].update(token_details=token_details(rows[mode]), reported_charges=reported_charges(rows[mode]),
                          missing_label_ids=[r["id"] for r in rows[mode] if r["status"] != "ok"])
        labels = [r["label"] if r["status"] == "ok" else EMPTY for r in rows[mode]]
        comparisons[mode] = {m: paired(truth, labels, pred) for m, pred in predictions.items()}
    methods.update({m: score_local(truth, pred) for m, pred in predictions.items()})
    return {
        "release": subset["release"], "split": subset["split"], "rows": COUNT, "first_id": 1, "last_id": COUNT,
        "parent_rows": subset["rows"], "parent_selection_sha256": digest(subset), "subset_sql_sha256": fingerprint(ids),
        "parent_manifest_sha256": {m: digest(manifests[m]) for m in MODES},
        "groups": groups, "classes": dict(Counter(truth)),
        "methods": methods, "kimi_runs": runs, "local_timing": timing, "paired_with_local": comparisons,
        "paired": paired_results({m: {"records": rows[m]} for m in MODES}),
    }


def render(summary):
    n = summary["rows"]
    methods, runs = summary["methods"], summary["kimi_runs"]
    sections = [
        f"# Классификация первых {n} MySQL-запросов",
        f"Взяты ID 1–{n} в порядке исходного прогона на {summary['parent_rows']} SQL. Выборка охватывает "
        f"{summary['groups']} групп. Для Kimi использованы исходные ответы zero-shot и few-shot на каждый SQL. "
        "Для ML и Regex предсказания получены при повторном запуске сохранённых детекторов. "
        "Это ретроспективный срез того же валидационного прогона. "
        "[Состав и порядок выборки](selection.json) · [Прогнозы локальных моделей и Regex](local_predictions.json)",
        _table(["Метод", "Верно", "Accuracy", "Macro-F1", "Weighted-F1", "Ложные тревоги на legit", "FPR на legit"],
               [[METHOD_NAMES[m], f"{s['correct']}/{n}", *[_number(s[k], 4) for k in ("accuracy", "macro_f1", "weighted_f1")],
                 f"{s['legit_false_positives']}/{summary['classes']['legit']}", _number(s["legit_fpr"], 4)]
                for m, s in methods.items()]),
        "В знаменатель входят все 300 запросов. Пропущенная метка считается ошибкой. "
        "Ложная тревога означает, что штатный запрос получил одну из четырёх остальных меток. "
        "[Пересчёт Kimi zero-shot после повтора № 95 с лимитом 8 192](retry_095/README.md)",
        "## F1 по классам",
        _table(["Класс", "Запросов", *METHOD_NAMES.values()],
               [[c, summary["classes"][c], *[_number(methods[m]["per_class"][c]["f1"], 4) for m in METHOD_NAMES]]
                for c in CLASSES]),
        "![Матрицы ошибок шести методов. Числа показывают количество запросов, цвет — долю внутри класса.](confusion.png)",
        "## Парное сравнение",
        f"С пятью примерами Kimi исправила {summary['paired']['few_shot_only']} ответов zero-shot. "
        f"Число новых ошибок составило {summary['paired']['zero_shot_only']}.",
        _table(["Режим Kimi", "Локальный метод", "Верны оба", "Верна только Kimi", "Верен только локальный", "Ошиблись оба"],
               [[METHOD_NAMES[m], METHOD_NAMES[local], p["both_correct"], p["kimi_only"], p["local_only"], p["both_wrong"]]
                for m, records in summary["paired_with_local"].items() for local, p in records.items()]),
        "## Задержка и расход токенов",
    ]
    times = []
    for mode, run in runs.items():
        t = run["all_latency_s"]
        times.append([METHOD_NAMES[mode], t["count"], _number(t["p50"] * 1000), _number(t["p95"] * 1000)])
    for method, t in summary["local_timing"]["methods"].items():
        times.append([METHOD_NAMES[method], t["calls"], _number(t["median_ms"]), _number(t["p95_ms"])])
    sections.extend([
        _table(["Метод", "Замеров", "Медиана на SQL, мс", "p95 на SQL, мс"], times),
        f"Для каждого локального метода выполнено {summary['local_timing']['passes']} прохода. "
        "У Kimi задержка взята из сохранённого ответа для каждого ID, включая запросы с ошибкой. "
        "Часть обращений выполнялась параллельно.",
        _table(["Режим Kimi", "Получено меток", "ID без метки", "Входные токены", "Выходные токены", "Всего токенов"],
               [[METHOD_NAMES[m], f"{r['valid']}/{n}", ", ".join(map(str, r["missing_label_ids"])) or "—",
                 *[r["tokens"][k] for k in ("prompt_tokens", "completion_tokens", "total_tokens")]]
                for m, r in runs.items()]),
        "Расход относится к исходным обращениям для первых 300 ID. Пересчёт выполнен локально. "
        "Precision, recall, FPR по каждому классу, расхождения по ID и детализация времени доступны "
        "в [summary.json](summary.json). [Полный прогон на 500 SQL](../mysql_llm_v3_kimi500/paired/README.md)",
        "## Воспроизведение",
        "Из корня проекта в окружении с зависимостями выполните две команды. Первая заново запускает "
        "локальные детекторы и измеряет задержку, вторая собирает отчёт по сохранённым прогнозам.",
        "```powershell\npython src/benchmark_mysql_latency.py --validation-300\npython src/report_mysql_llm_prefix.py\n```",
    ])
    return "\n\n".join(sections) + "\n"


if __name__ == "__main__":
    result = build_summary()
    report, chart = render(result), confusion_plot(result, methods=METHOD_NAMES)
    atomic_write(DEST / "summary.json", (json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode())
    atomic_write(DEST / "confusion.png", chart)
    atomic_write(DEST / "README.md", report.encode())
