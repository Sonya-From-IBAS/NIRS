"""Compare both frozen cascade gates at their fixed cutoffs and an equal 30-call budget."""

import json

from evaluate_mysql_routing import OUT as ROUTING, PREDICTIONS, align_kimi, load_predictions, replay_selection
from mysql_ml_evaluation import CLASSES, class_metrics
from mysql_ml_tuning import atomic_write
from mysql_routing_kimi_archive import load_kimi_300
from mysql_routing_thresholds import route
from report_mysql_llm_pilot import _latency
from report_mysql_llm_prefix import DEST as BASELINES, local_labels
from report_mysql_ml_v3 import fraction, number, percent, table
from storage import ROOT, file_hash
from train_mysql_ml import save_json


OUT = ROOT / "results/mysql_cascade_comparison_v3"
REFERENCE_BUDGET = "10"
MATCHED_CALLS = 30
NAMES = {"linear_svc": "LinearSVC", "multinomial_nb": "MultinomialNB",
         "logistic": "Logistic Regression", "random_forest": "Random Forest", "regex": "Regex", "kimi": "Kimi few-shot"}


def match_budget(rows, policy, budget):
    """Rank by signed distance to the row's cutoff, breaking ties in published ID order."""
    ranked = []
    for index, row in enumerate(rows):
        group = "legit" if row["predicted"] == "legit" else "other"
        threshold = policy["thresholds"][group]
        if threshold is not None:
            ranked.append((row[policy["score"]] - threshold, index))
    if not 0 <= budget <= len(ranked):
        raise ValueError("Call budget exceeds the number of predictions with a cutoff")
    selected = {index for _, index in sorted(ranked)[:budget]}
    return [index in selected for index in range(len(rows))]


def replay(rows, archive, selection):
    labels, run = replay_selection(rows, archive, selection)
    waits = [row["elapsed_s"] for row, sent in zip(archive, selection, strict=True) if sent]
    return labels, {**run, "calls": sum(selection), "api_latency_s": _latency(waits)}


def render(summary):
    scores, by_class = [], []
    for name in ("linear_svc", "multinomial_nb"):
        label = NAMES[name]
        for variant, caption in (("local", "Только ML"), ("fixed", "Каскад с фиксированными порогами"),
                                 ("matched", "Каскад, ровно 30 обращений")):
            run = summary["models"][name][variant]
            metrics = run["metrics"]
            scores.append([
                label, caption, run["calls"], fraction(metrics["correct"], metrics["rows"]),
                number(metrics["macro_f1"], 4), percent(metrics["legit_fpr"]), run.get("fixed", "—"),
                run.get("introduced", "—"), run["total_tokens"] if run["total_tokens"] is not None else "—",
                number(run.get("api_latency_s", {}).get("p50")),
            ])
            if variant in ("local", "matched"):
                by_class.append([label, caption, *(fraction(metrics["per_class"][c]["correct"],
                                                            metrics["per_class"][c]["support"]) for c in CLASSES)])
    for name, run in summary["baselines"].items():
        metrics = run["metrics"]
        scores.append([
            NAMES[name], "Отдельный детектор", run["calls"], fraction(metrics["correct"], metrics["rows"]),
            number(metrics["macro_f1"], 4), percent(metrics["legit_fpr"]), "—", "—",
            run["total_tokens"] if run["total_tokens"] is not None else "—",
            number(run.get("api_latency_s", {}).get("p50")),
        ])
    return "\n\n".join([
        "# Сравнение двух каскадов на общих MySQL-запросах",
        f"Все методы оценены на одних и тех же {summary['rows']} SQL открытой валидации. Для Kimi использованы "
        "сохранённые первичные ответы few-shot по инструкции третьей редакции. Каждый вызов принимал один SQL "
        "и пять учебных примеров. [Выборка и ответы Kimi](../mysql_llm_v3_kimi300/README.md) · "
        "[Решение по промпту](../mysql_kimi_routing_prompt_v3/README.md)",
        "Фиксированные пороги взяты из эксперимента с ориентиром 10 % на обучающих фолдах. Для сравнения при "
        "равном бюджете у каждой модели ранжируем запросы по разности «оценка уверенности минус её порог». "
        "Более низкое значение означает более раннюю передачу. При равенстве используем исходный ID запроса. "
        "Первые 30 получают сохранённую метку Kimi. Если она отсутствует, каскад сохраняет метку ML. "
        "Выбор ровно 30 запросов относится к пакетному сравнению. [Подбор порогов](../mysql_routing_v3/README.md)",
        "## Качество и расход",
        table(["Модель", "Вариант", "Вызовы Kimi", "Верно", "Macro-F1", "FPR на legit", "Исправлено",
               "Новых ошибок", "Токены", "Медиана вызова Kimi, с"], scores),
        "Время в таблице измерено в исходном API-прогоне и относится только к переданным запросам. "
        "Токены суммируются по тем же архивным вызовам.",
        "## Верные ответы по классам при равном бюджете",
        table(["Модель", "Вариант", *CLASSES], by_class),
        "Для воспроизведения запустите `python src/evaluate_mysql_cascade_comparison.py` из корня проекта.",
        "[Метрики, матрицы ошибок и параметры](summary.json) · [Решения по каждому SQL](decisions.jsonl)",
    ]) + "\n"


def main():
    manifest, models = load_predictions()
    routing = json.loads((ROUTING / "summary.json").read_bytes())
    if (routing["release"] != manifest["release"] or routing["prediction_sha256"] != file_hash(PREDICTIONS)
            or routing["reference_budget"] != int(REFERENCE_BUDGET)):
        raise ValueError("Fixed cutoffs refer to another classifier release or budget")
    archive = load_kimi_300()
    truth = [row["expected"] for row in archive]
    references = [dict(row, id=index) for index, row in enumerate(archive, start=1)]
    old = json.loads((BASELINES / "local_predictions.json").read_bytes())
    timing = json.loads((BASELINES / "local_timing.json").read_bytes())
    previous = local_labels(old, timing, references, manifest["release"])
    baseline = {name: {"metrics": class_metrics(truth, previous[name]), "calls": 0, "total_tokens": 0}
                for name in ("regex", "logistic", "random_forest")}
    baseline["kimi"] = {**routing["kimi_only"], "calls": len(archive),
                        "api_latency_s": _latency(row["elapsed_s"] for row in archive)}
    summary = {"release": manifest["release"], "rows": len(archive), "matched_calls": MATCHED_CALLS,
               "score_archive_sha256": routing["prediction_sha256"], "reference_budget": int(REFERENCE_BUDGET),
               "new_api_calls": 0, "baselines": baseline, "models": {}}
    decisions = [{"id": row["id"], "sql_sha256": row["sql_sha256"], "group_id": row["group_id"],
                  "expected": row["expected"], "kimi": row["label"]} for row in references]
    for name, predictions in models.items():
        fitted = routing["models"][name]
        if fitted["artifact_sha256"] != manifest["models"][name]["artifact"]["sha256"]:
            raise ValueError("Fixed cutoffs were fitted for different model weights")
        cohort = align_kimi(predictions["validation"], archive)
        local = [row["predicted"] for row in cohort]
        if name == "linear_svc" and local != previous[name]:
            raise ValueError("Current and published LinearSVC predictions differ")
        reference = fitted["budgets"][REFERENCE_BUDGET]
        policy = reference["policy"]
        fixed_flags = [route(policy, row) for row in cohort]
        fixed_labels, fixed = replay(cohort, archive, fixed_flags)
        if any(fixed[key] != value for key, value in reference["kimi300"].items()):
            raise ValueError("The fixed-threshold replay differs from the published results")
        matched_flags = match_budget(cohort, policy, MATCHED_CALLS)
        matched_labels, matched = replay(cohort, archive, matched_flags)
        summary["models"][name] = {
            "policy": policy, "artifact_sha256": fitted["artifact_sha256"],
            "local": {"metrics": class_metrics(truth, local), "calls": 0, "total_tokens": 0},
            "fixed": fixed, "matched": matched,
        }
        for index, decision in enumerate(decisions):
            decision[name] = {"local": local[index], "fixed": fixed_labels[index], "matched": matched_labels[index],
                              "fixed_routed": fixed_flags[index], "matched_routed": matched_flags[index]}
    OUT.mkdir(parents=True, exist_ok=True)
    save_json(OUT / "summary.json", summary)
    atomic_write(OUT / "decisions.jsonl", "".join(json.dumps(row) + "\n" for row in decisions).encode())
    atomic_write(OUT / "README.md", render(summary).encode())


if __name__ == "__main__":
    main()
