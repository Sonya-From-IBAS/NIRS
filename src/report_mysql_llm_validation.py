"""Reproduce the 500-query Kimi comparison from frozen receipts and local predictions."""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
import json
from math import isfinite
from statistics import mean

from mysql_ml_evaluation import class_metrics
from mysql_ml_pipeline import MODELS
from mysql_ml_tuning import atomic_write
from prepare_mysql_llm_validation import OUTPUT as SUBSET_DIR, PARENT_HASH, SIZE, fingerprint
from report_mysql_llm_models import KIMI_MODEL, _index
from report_mysql_llm_pilot import CLASSES, EMPTY, MODES, _number, _score, _table
from report_mysql_ml_v3 import NAMES as ML_NAMES
from run_mysql_llm_pilot import digest
from storage import ROOT


RESULTS = ROOT / "results"
OUT = RESULTS / "mysql_llm_v3_kimi500"
KIMI = "kimi31pro"
NAMES = {KIMI: "Kimi K3.1 Pro", **ML_NAMES, "regex": "Regex"}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def align(subset, manifest, archive, *, mode="few_shot"):
    ids = subset["sql_sha256"]
    if (len(ids) != SIZE or len(set(ids)) != SIZE or subset["rows"] != SIZE
            or subset["parent_sql_sha256"] != PARENT_HASH
            or subset["subset_sql_sha256"] != fingerprint(ids)):
        raise ValueError("Invalid frozen validation subset")
    if (manifest["release"] != subset["release"] or manifest["split"] != subset["split"]
            or manifest["release"] != "mysql-sql-only-v3" or manifest["split"] != "validation"
            or manifest["model"] != KIMI_MODEL or manifest["revision"] != "revision_3"
            or manifest["prompt_mode"] != mode):
        raise ValueError("Expected the frozen Kimi revision-3 five-class validation")
    if (manifest["selection_manifest_sha256"] != digest(subset)
            or manifest["subset_sql_sha256"] != subset["subset_sql_sha256"]):
        raise ValueError("Kimi requests refer to a different frozen selection")
    if archive["manifest_sha256"] != digest(manifest):
        raise ValueError("Response archive refers to a different request manifest")
    expected, received = _index(manifest["records"]), _index(archive["records"])
    if set(expected) != set(range(1, SIZE + 1)) or received.keys() != expected.keys():
        raise ValueError("Every frozen observation must have exactly one recorded outcome")
    ordered = []
    for i, key in enumerate(ids, 1):
        member, row = expected[i], received[i]
        if (member["sql_sha256"] != key or row["mode"] != KIMI
                or any(member[k] != row[k] for k in ("sql_sha256", "messages_sha256", "expected", "group_id"))):
            raise ValueError(f"Outcome differs from the frozen observation {i}")
        ordered.append(row)
    if Counter(r["expected"] for r in ordered) != subset["classes"]:
        raise ValueError("Observed targets differ from the frozen class quotas")
    return ordered


def local_predictions(subset, members, path, columns):
    wanted = {r["sql_sha256"]: r for r in members}
    seen, selected = set(), {}
    with gzip.open(path, "rt", encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["split"] != "validation":
                continue
            key = row["sql_sha256"]
            if key in seen:
                raise ValueError(f"Duplicate validation SQL in {path}")
            seen.add(key)
            if key in wanted:
                member = wanted[key]
                if (row["target_class"] != member["expected"] or row["group_id"] != member["group_id"]
                        or ("target_basis" in member and row["target_basis"] != member["target_basis"])):
                    raise ValueError(f"Local target or group differs for {key}")
                selected[key] = {m: row[c] for m, c in columns.items()}
    if fingerprint(seen) != subset["parent_sql_sha256"] or selected.keys() != wanted.keys():
        raise ValueError(f"Prediction population differs from the frozen validation in {path}")
    return {m: [selected[k][m] for k in subset["sql_sha256"]] for m in columns}


def enrich(score):
    """One-vs-rest rates include all reference rows. Abstentions never predict an attack."""
    per_class = score["per_class"]
    total = sum(v["support"] for v in per_class.values())
    for v in per_class.values():
        negatives = total - v["support"]
        fp = v["predicted"] - v["correct"]
        v.update(false_positives=fp, false_negatives=v["support"] - v["correct"],
                 true_negatives=negatives - fp, fpr=fp / negatives if negatives else None)
    cm = score["confusion_matrix"]
    alerts = sum(cm["legit"][c] for c in CLASSES if c != "legit")
    legit = per_class["legit"]["support"]
    score.update(weighted_f1=sum((r["f1"] or 0) * r["support"] for r in per_class.values()) / total,
                 legit_false_positives=alerts, legit_fpr=alerts / legit if legit else None)
    return score


def paired(truth, kimi_labels, local):
    pairs = Counter((k == y, p == y) for y, k, p in zip(truth, kimi_labels, local, strict=True))
    return {"both_correct": pairs[True, True], "kimi_only": pairs[True, False],
            "local_only": pairs[False, True], "both_wrong": pairs[False, False]}


def reported_charges(rows):
    """Keep only provider-supplied amounts, preserving their currency and coverage."""
    charges = defaultdict(list)
    for row in rows:
        usage = row.get("usage") or {}
        billing = row.get("billing") or usage.get("billing") or {}
        if isinstance(billing, dict) and billing.get("amount") is not None:
            amount, unit = billing["amount"], billing.get("currency")
        elif usage.get("cost_usd") is not None:
            amount, unit = usage["cost_usd"], "USD"
        elif usage.get("cost") is not None:
            amount, unit = usage["cost"], usage.get("currency")
        else:
            continue
        if isinstance(amount, (int, float)) and not isinstance(amount, bool) and isfinite(amount):
            charges[unit or "unspecified"].append(amount)
    return {unit: {"amount": sum(amounts), "calls": len(amounts)} for unit, amounts in charges.items()}


def token_detail(usage, group, field):
    """Some providers return a token breakdown directly in usage instead of nesting it."""
    usage = usage or {}
    nested = (usage.get(group) or {}).get(field)
    return nested if nested is not None else usage.get(field)


def token_details(rows):
    totals = {}
    for group, fields in (("prompt_tokens_details", ("cached_tokens", "created_cache_tokens")),
                          ("completion_tokens_details", ("reasoning_tokens",))):
        for field in fields:
            values = [token_detail(r.get("usage"), group, field) for r in rows]
            known = [n for n in values if n is not None]
            if known:
                totals[field] = {"tokens": sum(known), "calls": len(known)}
    return totals


def build_summary(subset, manifest, archive, saved_scores, local, timing, local_time, *, mode="few_shot"):
    rows = align(subset, manifest, archive, mode=mode)
    if timing["manifest_sha256"] != archive["manifest_sha256"]:
        raise ValueError("Elapsed run time refers to a different request manifest")
    truth = [r["expected"] for r in rows]
    kimi_labels = [r["label"] if r["status"] == "ok" else EMPTY for r in rows]
    raw = _score(rows)
    scores = {KIMI: enrich({k: raw[k] for k in ("correct", "accuracy", "macro_f1", "per_class",
                                                 "confusion_matrix")})}
    if (saved_scores["release"] != subset["release"] or saved_scores["subset_sql_sha256"] != subset["subset_sql_sha256"]
            or set(local) != set(NAMES) - {KIMI} or local.keys() != saved_scores["methods"].keys()):
        raise ValueError("Local scores refer to different methods or validation subset")
    comparisons = {}
    for method, labels in local.items():
        score = class_metrics(truth, labels)
        if score != saved_scores["methods"][method]:
            raise ValueError(f"Recomputed {method} metrics disagree with the published subset")
        matrix = {c: dict(zip(CLASSES, counts, strict=True), no_answer=0)
                  for c, counts in zip(CLASSES, score["confusion_matrix"], strict=True)}
        scores[method] = enrich({k: score[k] for k in ("correct", "accuracy", "macro_f1", "per_class")}
                                | {"confusion_matrix": matrix})
        comparisons[method] = paired(truth, kimi_labels, labels)
    if (local_time["rows"] != len(truth) or local_time["release"] != subset["release"]
            or local_time["split"] != "validation" or local_time["population_sha256"] != subset["subset_sql_sha256"]
            or local_time["passes"] <= 0 or local_time["methods"].keys() != local.keys()
            or any(t["calls"] != len(truth) * local_time["passes"] for t in local_time["methods"].values())):
        raise ValueError("Local latency benchmark is not aligned with the frozen subset")
    latency = {}
    for key, group in (("all_latency_s", rows), ("latency_s", [r for r in rows if r["status"] == "ok"]),
                       ("failed_latency_s", [r for r in rows if r["status"] != "ok"])):
        values = [r["elapsed_s"] for r in group if r["elapsed_s"] is not None]
        latency[key] = dict(raw[key], mean=mean(values) if values else None)
    previous, current = timing.get("previous_interval_s"), timing.get("current_session_s")
    active = previous + current if previous is not None and current is not None else None
    return {
        "release": manifest["release"], "split": manifest["split"], "model": manifest["model"],
        "provider": manifest["provider"], "revision": manifest["revision"], "prompt_mode": manifest["prompt_mode"],
        "rows": len(rows), "classes": list(CLASSES), "subset_sql_sha256": subset["subset_sql_sha256"],
        "parent_sql_sha256": subset["parent_sql_sha256"], "manifest_sha256": archive["manifest_sha256"],
        "groups": subset["groups"], "sqli_groups": subset["sqli_groups"], "methods": scores, "paired": comparisons,
        "kimi_run": {"status_counts": raw["status_counts"], "tokens": raw["tokens"], "token_details": token_details(rows),
                     "reported_charges": reported_charges(rows), "wall_s": timing["wall_s"],
                     "previous_interval_s": previous, "current_session_s": current,
                     "active_s": active, "resumed_after": timing.get("resumed_after"),
                     "actual_models": dict(Counter(r["actual_model"] for r in rows if r.get("actual_model"))),
                     "error_types": dict(Counter(r["error_type"] for r in rows if r.get("error_type"))),
                     "http_status_counts": dict(Counter(str(r["http_status"]) for r in rows if r.get("http_status"))),
                     **latency},
        "local_timing": local_time,
    }


def render(summary):
    rows, scores = summary["rows"], summary["methods"]
    run, local_time = summary["kimi_run"], summary["local_timing"]
    kimi = scores[KIMI]
    mode = summary["prompt_mode"].replace("_", "-")
    prompt = ("В zero-shot Kimi получила инструкцию и один SQL в каждом вызове."
              if summary["prompt_mode"] == "zero_shot" else
              "В few-shot к инструкции добавлены пять размеченных примеров из обучения.")
    lines = [
        f"# Kimi {mode}, ML и Regex на валидации MySQL v3",
        f"Kimi K3.1 Pro правильно классифицировала {kimi['correct']} из {rows} запросов "
        f"(accuracy {_number(100 * kimi['accuracy'], 1)} %, macro-F1 {_number(kimi['macro_f1'], 4)}). "
        f"Все пять методов оценены по одним и тем же SQL. Для Kimi использована третья редакция инструкции. {prompt}",
        f"Из полной валидации отобраны {rows} запросов пропорционально частоте пяти классов. "
        f"Выборка охватывает {summary['groups']} групп, в том числе {summary['sqli_groups']} групп с классом `sqli`. "
        "Эталон описывает класс по тексту SQL.",
        _table(["Метод", "Верно", "Accuracy", "Macro-F1", "Weighted-F1", "Ложные тревоги на legit", "FPR на legit"],
               [[NAMES[m], f"{s['correct']}/{rows}", _number(s["accuracy"], 4), _number(s["macro_f1"], 4),
                 _number(s["weighted_f1"], 4), f"{s['legit_false_positives']}/{s['per_class']['legit']['support']}",
                 _number(s["legit_fpr"], 4)] for m, s in scores.items()]),
        "Macro-F1 даёт каждому классу одинаковый вес. Weighted-F1 взвешивает классы по числу запросов. "
        "Каждый ответ Kimi с ошибкой API или формата учитывается как пропуск истинного класса. "
        "Ложная тревога на legit означает, что запросу с эталоном legit присвоен один из остальных четырёх классов.",
        "## Результаты Kimi по классам",
        _table(["Эталон", "Запросов", "Верно", "Precision", "Recall", "F1", "FPR"],
               [[c, p["support"], p["correct"], *[_number(p[f], 4) for f in ("precision", "recall", "f1", "fpr")]]
                for c, p in kimi["per_class"].items()]),
        "В этой таблице FPR каждого класса равна доле запросов из остальных четырёх классов, "
        "которым модель ошибочно присвоила рассматриваемый класс.",
        "### Матрица ошибок Kimi",
        _table(["Эталон / прогноз", *CLASSES, "Без ответа"],
               [[c, *(kimi["confusion_matrix"][c][p] for p in (*CLASSES, EMPTY))] for c in CLASSES]),
        "![Матрица ошибок с долями по строкам](confusion.png)",
        "## Парное сравнение с Kimi",
        _table(["Локальный метод", "Верны оба", "Верна только Kimi", "Верен только локальный", "Ошиблись оба"],
               [[NAMES[m], p["both_correct"], p["kimi_only"], p["local_only"], p["both_wrong"]]
                for m, p in summary["paired"].items()]),
        "## Время и расход",
        f"У Kimi измерено время отдельного вызова API, включая ожидание ответа и проверку его формата. "
        f"Для каждого локального метода выполнено {local_time['passes']} прохода по тем же {rows} SQL. "
        "Локальный замер включает предобработку и получение класса загруженным детектором.",
    ]
    times = []
    for name, key in (("Kimi · все исходы", "all_latency_s"), ("Kimi · валидные ответы", "latency_s"),
                      ("Kimi · ошибки", "failed_latency_s")):
        latency = run[key]
        times.append([name, latency["count"], *[_number(1000 * latency[k], 2) if latency[k] is not None else "—"
                                                 for k in ("mean", "p50", "p95")]])
    for method in summary["paired"]:
        latency = local_time["methods"][method]
        times.append([NAMES[method], latency["calls"],
                      *[_number(latency[k], 2) for k in ("mean_ms", "median_ms", "p95_ms")]])
    lines.append(_table(["Метод и исход", "Замеров", "Среднее, мс", "p50, мс", "p95, мс"], times))
    if run["wall_s"] is not None:
        lines.append(f"От запуска до завершения прогона Kimi прошло {_number(run['wall_s'])} с.")
    if run["active_s"] is not None:
        if run["resumed_after"]:
            lines.append(f"После запроса № {run['resumed_after']} прогон был приостановлен. "
                         f"Первый интервал работы оценён по времени записи последнего ответа "
                         f"({_number(run['previous_interval_s'])} с). После возобновления прошло "
                         f"{_number(run['current_session_s'])} с. Суммарное время работы без ручной паузы "
                         f"составило примерно {_number(run['active_s'])} с.")
        else:
            lines.append(f"Обработка запросов заняла {_number(run['active_s'])} с.")
    counts = run["status_counts"]
    lines.append(f"Валидных ответов Kimi — {counts.get('ok', 0)}, ошибок API — {counts.get('api_error', 0)}, "
                 f"ошибок формата — {counts.get('invalid_response', 0)}.")
    tokens = run["tokens"]
    lines.append(_table(["Токены по данным провайдера", "Количество", "Вызовов с данными"],
                        [[name, tokens[key] if tokens[key] is not None else "—", tokens[key + "_calls"]]
                         for key, name in (("prompt_tokens", "Входные"), ("completion_tokens", "Выходные"),
                                           ("total_tokens", "Всего"))]))
    if run["token_details"]:
        names = {"cached_tokens": "Чтение кэша", "created_cache_tokens": "Запись в кэш",
                 "reasoning_tokens": "Рассуждение модели"}
        lines.append(_table(["Детализация учтённых токенов", "Количество", "Вызовов с данными"],
                            [[names[k], v["tokens"], v["calls"]] for k, v in run["token_details"].items()]))
    if run["reported_charges"]:
        lines.append(_table(["Валюта", "Сумма по данным провайдера", "Вызовов с данными"],
                            [[unit, amount["amount"], amount["calls"]] for unit, amount in run["reported_charges"].items()]))
    else:
        lines.append("Сведения о списанной сумме в ответах провайдера отсутствуют.")
    return "\n\n".join(lines) + "\n"


def confusion_plot(summary, *, methods=None):
    from io import BytesIO
    import numpy as np
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.ticker import PercentFormatter

    methods = methods or {KIMI: f"{NAMES[KIMI]} {summary['prompt_mode'].replace('_', '-')}"}
    columns = min(2, len(methods))
    rows = (len(methods) + columns - 1) // columns
    fig = Figure(figsize=(7 * columns + 1, 4.5 * rows + .5), layout="constrained")
    FigureCanvasAgg(fig)
    axes = fig.subplots(rows, columns, squeeze=False)
    for ax, (method, name) in zip(axes.flat, methods.items()):
        cm = summary["methods"][method]["confusion_matrix"]
        counts = np.asarray([[cm[c][p] for p in (*CLASSES, EMPTY)] for c in CLASSES])
        fractions = counts / counts.sum(axis=1, keepdims=True)
        im = ax.imshow(fractions, vmin=0, vmax=1, cmap="Blues", interpolation="nearest")
        for (i, j), n in np.ndenumerate(counts):
            ax.text(j, i, str(n), ha="center", va="center", color="white" if fractions[i, j] > .58 else "#172734")
        ax.set_xticks(range(len(CLASSES) + 1), labels=[*CLASSES, "без ответа"], rotation=30, ha="right")
        ax.set_yticks(range(len(CLASSES)), labels=CLASSES)
        title = name if len(methods) > 1 else f"{name} · {summary['rows']} запросов валидации"
        ax.set(xlabel="Прогноз", ylabel="Эталон", title=title)
    if len(methods) > 1:
        fig.suptitle(f"Матрицы ошибок · {summary['rows']} запросов валидации")
    for ax in axes.flat[len(methods):]:
        ax.set_visible(False)
    fig.colorbar(im, ax=axes.ravel().tolist(), shrink=.8, label="Доля внутри эталонного класса", format=PercentFormatter(1))
    output = BytesIO()
    fig.savefig(output, format="png", dpi=180, facecolor="white")
    return output.getvalue()


def read_local_predictions(subset, members):
    local = local_predictions(subset, members, RESULTS / "mysql_ml_v3/predictions.csv.gz", {m: m for m in MODELS})
    local.update(local_predictions(subset, members, RESULTS / "mysql_regex_v3/predictions.csv.gz", {"regex": "prediction"}))
    return local


def publish(folder=OUT, *, mode="few_shot"):
    if mode not in MODES:
        raise ValueError(f"Unknown prompt mode {mode}")
    dest = folder / mode if mode == "zero_shot" else folder
    subset = read(SUBSET_DIR / "validation_500.json")
    manifest, archive = read(dest / "manifest.json"), read(dest / "responses.json")
    local = read_local_predictions(subset, manifest["records"])
    summary = build_summary(subset, manifest, archive, read(SUBSET_DIR / "local_methods_500.json"), local,
                            read(dest / "timing.json"), read(folder / "local_timing.json"), mode=mode)
    report, plot = render(summary), confusion_plot(summary)
    atomic_write(dest / "summary.json", (json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode())
    atomic_write(dest / "confusion.png", plot)
    atomic_write(dest / "README.md", report.encode())
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=MODES, default="few_shot")
    publish(mode=parser.parse_args().mode)
