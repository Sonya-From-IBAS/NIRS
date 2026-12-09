"""Compare zero-shot and few-shot Kimi with four local detectors using saved validation outcomes."""
import json

from mysql_llm_validation_inputs import PILOT_SHA256, SELECTION_SHA256
from mysql_ml_tuning import atomic_write
from report_mysql_llm_models import _compare_inputs, _index, _paired_details
from report_mysql_llm_pilot import CLASSES, MODES, _number, _table
from report_mysql_llm_validation import (KIMI, NAMES, OUT, SUBSET_DIR, build_summary, confusion_plot,
                                         read, read_local_predictions)
from run_mysql_llm_kimi import OUT3
from run_mysql_llm_pilot import digest


ZERO, FEW = MODES
METHOD_NAMES = {ZERO: "Kimi zero-shot", FEW: "Kimi few-shot", **{m: n for m, n in NAMES.items() if m != KIMI}}


def check_manifests(subset, manifests):
    zero, few = (manifests[m] for m in MODES)
    if digest(subset) != SELECTION_SHA256:
        raise ValueError("Expected the frozen 500-row selection")
    pilot = read(OUT3 / "manifest.json")
    if digest(pilot) != PILOT_SHA256 or few["pilot_manifest_sha256"] != PILOT_SHA256:
        raise ValueError("Expected the frozen revision-3 Kimi pilot")
    for field in ("model", "provider", "parameters", "system_sha256", "classes", "demonstrations",
                  "max_concurrency", "sdk_retries", "release", "revision"):
        if few[field] != pilot[field]:
            raise ValueError(f"{field} differs from the frozen pilot")
    if (few["prompt_mode"] != FEW or zero["prompt_mode"] != ZERO or len(few["demonstrations"]) != 5
            or zero["demonstrations"] != []):
        raise ValueError("Expected zero demonstrations for zero-shot and five for few-shot")
    differing = {"prompt_mode", "demonstrations", "records"}
    for field in (few.keys() | zero.keys()) - differing:
        if field not in few or field not in zero or few[field] != zero[field]:
            raise ValueError(f"{field} differs between Kimi modes")
    reference, candidate = _index(few["records"]), _index(zero["records"])
    _compare_inputs(reference, candidate, ("sql_sha256", "group_id", "expected", "target_basis",
                                           "action_class", "obfuscated", "source"))
    if any(r["messages_sha256"] == reference[i]["messages_sha256"] for i, r in candidate.items()):
        raise ValueError("Expected distinct message hashes for zero-shot and few-shot")


def paired_results(archives):
    indexed = [_index(archives[m]["records"]) for m in MODES]
    by_class, differences = _paired_details(*indexed, modes=MODES)
    counts = {field: sum(p[field] for p in by_class.values()) for field in next(iter(by_class.values()))}
    fixed = [d["id"] for d in differences if d[FEW] == d["expected"]]
    regressed = [d["id"] for d in differences if d[ZERO] == d["expected"]]
    return {**counts, "fixed_ids": fixed, "regressed_ids": regressed, "by_class": by_class,
            "disagreements": differences}


def render(summary):
    scores, pairwise, runs = summary["methods"], summary["paired"], summary["kimi_runs"]
    total = summary["rows"]
    sections = [
        "# Сравнение Kimi zero-shot, Kimi few-shot, ML и Regex на MySQL v3",
        f"Все шесть методов оценены на одних и тех же {total} SQL из валидации. "
        f"Выборка охватывает {summary['groups']} групп, включая {summary['sqli_groups']} групп с SQLi. "
        "Оба режима Kimi K3.1 Pro использовали одну системную инструкцию третьей редакции "
        "и одинаковые параметры модели. В few-shot к инструкции добавлены пять размеченных примеров из обучения.",
        _table(["Метод", "Верно", "Accuracy", "Macro-F1", "Weighted-F1", "Ложные тревоги на legit", "FPR на legit"],
               [[METHOD_NAMES[m], f"{s['correct']}/{total}", *[_number(s[k], 4) for k in ("accuracy", "macro_f1", "weighted_f1")],
                 f"{s['legit_false_positives']}/{s['per_class']['legit']['support']}", _number(s["legit_fpr"], 4)]
                for m, s in scores.items()]),
        "В знаменатель входят все запросы. Ошибка API или формата ответа считается пропуском эталонного класса. "
        "Ложная тревога на legit означает, что штатному запросу присвоен класс атаки.",
        "## Что изменили пять примеров",
        f"После добавления примеров число исправленных ответов составило {pairwise['few_shot_only']}, "
        f"число новых ошибок — {pairwise['zero_shot_only']}. Совпали с эталоном в обоих режимах "
        f"{pairwise['both_correct']} из {total} прогнозов. Оба режима ошиблись в {pairwise['both_wrong']} случаях.",
        _table(["Эталон", "Запросов", "Верны оба", "Верен только zero-shot", "Верен только few-shot", "Ошиблись оба"],
               [[label, sum(p.values()), p["both_correct"], p["zero_shot_only"], p["few_shot_only"], p["both_wrong"]]
                for label, p in pairwise["by_class"].items()]),
        "## F1 по эталонным классам",
        _table(["Класс", "Запросов", *METHOD_NAMES.values()],
               [[label, scores[FEW]["per_class"][label]["support"],
                 *[_number(scores[m]["per_class"][label]["f1"], 4) for m in METHOD_NAMES]] for label in CLASSES]),
        "![Матрицы ошибок всех шести методов. Числа показывают количество SQL, цвет — долю внутри класса.](confusion.png)",
        "## Парное сравнение с локальными методами",
        _table(["Режим Kimi", "Локальный метод", "Верны оба", "Верна только Kimi", "Верен только локальный", "Ошиблись оба"],
               [[METHOD_NAMES[mode], METHOD_NAMES[m], p["both_correct"], p["kimi_only"], p["local_only"], p["both_wrong"]]
                for mode in MODES for m, p in summary["paired_with_local"][mode].items()]),
        "## Время и расход токенов",
    ]
    times, tokens = [], []
    for mode, run in runs.items():
        name = METHOD_NAMES[mode]
        for key, group in (("all_latency_s", "все"), ("latency_s", "валидные"), ("failed_latency_s", "ошибки")):
            t = run[key]
            times.append([f"{name} · {group}", t["count"], *[_number(t[k] * 1000 if t[k] is not None else None)
                                                              for k in ("mean", "p50", "p95")]])
        for key, kind in (("prompt_tokens", "Входные"), ("completion_tokens", "Выходные"), ("total_tokens", "Всего")):
            amount = run["tokens"][key]
            tokens.append([name, kind, amount if amount is not None else "—", run["tokens"][key + "_calls"]])
    for method, t in summary["local_timing"]["methods"].items():
        times.append([METHOD_NAMES[method], t["calls"], *[_number(t[k]) for k in ("mean_ms", "median_ms", "p95_ms")]])
    sections.extend([
        _table(["Режим Kimi", "Валидные ответы", "Ошибки API", "Ошибки формата", "Время работы, с", "От старта до завершения, с"],
               [[METHOD_NAMES[m], *[run["status_counts"].get(k, 0) for k in ("ok", "api_error", "invalid_response")],
                 _number(run.get("active_s")), _number(run["wall_s"])] for m, run in runs.items()]),
        _table(["Метод и исход", "Замеров", "Среднее, мс", "p50, мс", "p95, мс"], times),
        "Для Kimi измерено время отдельного вызова API. Время работы складывается из интервалов обработки при параллельных вызовах. "
        "Время от старта до завершения включает ручную паузу после остановки zero-shot. "
        f"Для локальных методов выполнено {summary['local_timing']['passes']} прохода по выборке с предобработкой "
        "и получением класса загруженным детектором.",
        _table(["Режим Kimi", "Токены", "По данным провайдера", "Вызовов с данными"], tokens),
    ])
    charges = [[METHOD_NAMES[m], unit, value["amount"], value["calls"]]
               for m, run in runs.items() for unit, value in run["reported_charges"].items()]
    if charges:
        sections.append(_table(["Режим Kimi", "Валюта", "Сумма по данным провайдера", "Вызовов с суммой"], charges))
    else:
        sections.append("Провайдер не указал списанную сумму ни для одного вызова.")
    sections.append("Метрики по классам, ID исправленных и ухудшенных ответов и детализация токенов "
                    "собраны в [summary.json](summary.json).")
    return "\n\n".join(sections) + "\n"


def publish(folder=OUT):
    subset = read(SUBSET_DIR / "validation_500.json")
    paths = {ZERO: folder / ZERO, FEW: folder}
    manifests = {m: read(path / "manifest.json") for m, path in paths.items()}
    check_manifests(subset, manifests)
    archives = {m: read(path / "responses.json") for m, path in paths.items()}
    local_time = read(folder / "local_timing.json")
    saved_scores = read(SUBSET_DIR / "local_methods_500.json")
    local = read_local_predictions(subset, manifests[FEW]["records"])
    reports = {}
    for mode, path in paths.items():
        model = manifests[mode]["model"].removeprefix("hf:")
        for row in archives[mode]["records"]:
            actual = row.get("actual_model")
            if (actual is not None or row["status"] == "ok") and (actual or "").removeprefix("hf:") != model:
                raise ValueError(f"Unexpected actual_model for {mode}, observation {row['id']}")
        reports[mode] = build_summary(subset, manifests[mode], archives[mode], saved_scores, local,
                                      read(path / "timing.json"), local_time, mode=mode)
    few = reports[FEW]
    summary = {k: few[k] for k in ("release", "split", "model", "provider", "revision", "rows", "classes", "groups",
                                   "sqli_groups", "parent_sql_sha256", "subset_sql_sha256", "local_timing")}
    summary.update(
        parameters=manifests[FEW]["parameters"], system_sha256=manifests[FEW]["system_sha256"],
        selection_manifest_sha256=SELECTION_SHA256,
        manifest_sha256={m: r["manifest_sha256"] for m, r in reports.items()},
        demonstrations={m: manifests[m]["demonstrations"] for m in MODES},
        methods={**{m: r["methods"][KIMI] for m, r in reports.items()},
                 **{m: few["methods"][m] for m in local}},
        kimi_runs={m: r["kimi_run"] for m, r in reports.items()},
        paired=paired_results(archives), paired_with_local={m: r["paired"] for m, r in reports.items()},
    )
    report, plot = render(summary), confusion_plot(summary, methods=METHOD_NAMES)
    dest = folder / "paired"
    dest.mkdir(exist_ok=True)
    atomic_write(dest / "summary.json", (json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode())
    atomic_write(dest / "confusion.png", plot)
    atomic_write(dest / "README.md", report.encode())
    return summary


if __name__ == "__main__":
    publish()
