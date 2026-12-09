"""Report an LLM validation run on the frozen 300 SQL or inspect an interrupted run."""
import argparse
from collections import Counter
from datetime import datetime
import json
from statistics import mean

from detector_llm import _unique_object
from mysql_ml_tuning import atomic_write
from report_mysql_llm_models import _compare_inputs, _index, _paired_details
from report_mysql_llm_paired_validation import METHOD_NAMES, paired_results
from report_mysql_llm_pilot import CLASSES, MODES, _latency, _number, _score, _table
from report_mysql_llm_prefix import COUNT, DEST, build_summary as baseline_summary, score_local
from report_mysql_llm_validation import OUT, confusion_plot, enrich, read, reported_charges, token_detail, token_details
from run_mysql_llm_300 import CANDIDATES, roots
from run_mysql_llm_pilot import digest
from smoke_mysql_llm_v3 import save


NAMES = {"glm53": "GLM-5.3", "gptoss120": "GPT-OSS-120B", "qwen38": "Qwen3.8-27B"}


def compare_predictions(rows, kimi_archive, local_predictions):
    candidate = _index(rows)
    kimi = {i: row for i, row in _index(kimi_archive).items() if i in candidate}
    svc = _index([dict(row, label=row["linear_svc"], status="ok") for row in local_predictions])
    fields = ("sql_sha256", "group_id", "expected")
    comparisons = {}
    for name, reference, keys in (("kimi", kimi, (*fields, "messages_sha256")), ("linear_svc", svc, fields)):
        _compare_inputs(candidate, reference, keys)
        by_class, _ = _paired_details(candidate, reference, modes=("model", "reference"))
        comparisons[name] = {k: sum(c[k] for c in by_class.values()) for k in next(iter(by_class.values()))}
    return comparisons, list(kimi.values())


def response_profile(rows, max_tokens):
    elapsed = [r["elapsed_s"] for r in rows if r.get("elapsed_s") is not None]
    reasoning = token_details(rows).get("reasoning_tokens", {"calls": 0, "tokens": None})
    reached_limit = sum(r.get("finish_reason") == "length" for r in rows)
    return {
        "calls": len(rows), "max_tokens": max_tokens, "length_outcomes": reached_limit,
        "length_rate": reached_limit / len(rows),
        "latency_s": {**_latency(elapsed), "mean": mean(elapsed) if elapsed else None},
        "reasoning_tokens": {**reasoning, "mean": reasoning["tokens"] / reasoning["calls"] if reasoning["calls"] else None},
    }


def verify_manifest(manifest, reference, selection, model, mode):
    if (manifest["model"] != model["model"] or manifest["provider"] != model["provider"]
            or manifest["parameters"] != model["parameters"] or manifest["prompt_mode"] != mode
            or manifest["selection_manifest_sha256"] != digest(selection)
            or manifest["reference_manifest_sha256"] != digest(reference)
            or manifest["attempt_cap"] != COUNT or manifest["rows"] != COUNT
            or manifest["records"] != reference["records"][:COUNT]
            or [r["sql_sha256"] for r in manifest["records"]] != selection["sql_sha256"]
            or any(manifest[k] != reference[k] for k in ("release", "split", "revision", "system_sha256",
                                                          "demonstrations", "classes", "sdk_retries", "max_concurrency"))):
        raise ValueError(f"{mode} differs from the frozen prompt, cohort or model settings")


def verify_receipt(row, member, model):
    if (row["mode"] != model["name"] or any(row[k] != value for k, value in member.items())
            or row["status"] not in ("ok", "api_error", "invalid_response")
            or (row["status"] == "ok" and (row.get("label") not in CLASSES or
                (row.get("actual_model") or "").removeprefix("hf:") != model["model"].removeprefix("hf:")))):
        raise ValueError(f"Unexpected receipt at frozen ID {member['id']}")


def format_issue(row):
    if row.get("finish_reason") != "stop":
        return "generation_did_not_finish"
    content = row.get("content")
    if not isinstance(content, str) or not content.strip():
        return "missing_final_content"
    try:
        answer = json.loads(content, object_pairs_hook=_unique_object)
    except ValueError:
        return "invalid_json"
    if not isinstance(answer, dict) or set(answer) != {"label", "reason"}:
        return "unexpected_json_fields"
    if answer["label"] not in CLASSES:
        return "unknown_class"
    if not isinstance(answer["reason"], str) or not answer["reason"].strip():
        return "missing_justification"
    return "other_response_validation_error"


def session_timing(local, folder, model, manifest_hash, count, timing=None):
    """Split the original on-disk intervals at reviewed stops, excluding operator pauses."""
    cuts = set()
    for path in folder.glob("stopped_at_*.json"):
        checkpoint = read(path)
        if checkpoint["manifest_sha256"] != manifest_hash:
            raise ValueError(f"Checkpoint from another run at {path}")
        if 0 < checkpoint["attempted"] < count:
            cuts.add(checkpoint["attempted"])
    if timing and timing.get("resumed_after"):
        cuts.add(timing["resumed_after"])
    start = local / "start.json"
    first = read(start).get("started_utc") if start.is_file() else None
    result = {"wall_s": timing["wall_s"] if timing else None, "active_s": None, "session_intervals_s": []}
    boundaries = [0, *sorted(cuts), count]
    for begin, end in zip(boundaries, boundaries[1:]):
        if end == begin:
            continue
        if timing and end == count and timing.get("current_session_s") is not None:
            length = timing["current_session_s"]
        elif timing and begin == 0 and end == timing.get("resumed_after"):
            length = timing.get("previous_interval_s")
        else:
            receipts = [local / f"{i:02d}-{model['name']}.json" for i in range(begin + 1, end + 1)]
            markers = [p.with_suffix(".reserved") for p in receipts]
            length = None
            if all(p.is_file() for p in receipts + markers) and (begin or first):
                # The last completed call in a parallel wave can have any request ID.
                started = min(p.stat().st_mtime for p in markers) if begin else datetime.fromisoformat(first).timestamp()
                finished = max(p.stat().st_mtime for p in receipts)
                length = finished - started if finished >= started else None
                if end == count and first and not timing:
                    result["wall_s"] = finished - datetime.fromisoformat(first).timestamp()
        result["session_intervals_s"].append(length)
    intervals = result["session_intervals_s"]
    if intervals and all(s is not None for s in intervals):
        result["active_s"] = sum(intervals)
    return result


def partial_status(local, manifest, model):
    rows, reserved, waiting, errors = [], [], [], []
    start = local / "start.json"
    if start.exists() and read(start)["manifest_sha256"] != digest(manifest):
        raise ValueError("Run start belongs to a different manifest")
    for member in manifest["records"]:
        i = member["id"]
        stem = f"{i:02d}-{model['name']}"
        path, marker = local / (stem + ".json"), local / (stem + ".reserved")
        if not marker.is_file():
            if path.exists():
                raise ValueError(f"Receipt without a reservation at ID {i}")
            continue
        if marker.read_text(encoding="ascii") != member["messages_sha256"] or not start.is_file():
            raise ValueError(f"Reservation differs from the frozen run at ID {i}")
        reserved.append(i)
        if not path.is_file():
            waiting.append(i)
            continue
        row = read(path)
        verify_receipt(row, member, model)
        rows.append(row)
        if row["status"] != "ok":
            err = {k: row[k] for k in ("id", "status", "finish_reason", "http_status", "error_type",
                                        "retry_after_s", "elapsed_s") if k in row}
            usage = row.get("usage") or {}
            content = row.get("content")
            err.update(has_final_content=bool(content), content_chars=len(content) if isinstance(content, str) else None,
                       max_tokens=manifest["parameters"].get("max_tokens"),
                       completion_tokens=usage.get("completion_tokens"),
                       reasoning_tokens=token_detail(usage, "completion_tokens_details", "reasoning_tokens"))
            if row["status"] == "invalid_response":
                err["format_issue"] = format_issue(row)
            errors.append(err)
    if len(list(local.glob(f"*-{model['name']}.reserved"))) != len(reserved):
        raise ValueError("Reservations outside the frozen cohort")
    totals = [(r.get("usage") or {}).get("total_tokens") for r in rows]
    return {"planned": len(manifest["records"]), "reserved": len(reserved), "receipts": len(rows),
            "unknown_outcome_ids": waiting, "valid": sum(r["status"] == "ok" for r in rows),
            "length_outcomes": sum(r.get("finish_reason") == "length" for r in rows),
            "correct_among_receipts": sum(r["status"] == "ok" and r["label"] == r["expected"] for r in rows),
            "statuses": dict(Counter(r["status"] for r in rows)), "errors": errors,
            "known_total_tokens": sum(t for t in totals if t is not None),
            "receipts_with_usage": sum(t is not None for t in totals),
            "first_unreserved_id": next((r["id"] for r in manifest["records"] if r["id"] not in reserved), None)}


def export_qwen_labels(folder, rows):
    """Annotate already verified receipts without changing the predictions used for scoring."""
    annotated = []
    for row in rows:
        prediction = row["label"] if row["status"] == "ok" else None
        reference = row["expected"]
        annotated.append({
            "id": row["id"], "sql_sha256": row["sql_sha256"], "reference_label": reference,
            "qwen_label": prediction, "final_label": prediction if prediction is not None else reference,
            "label_source": "qwen" if prediction is not None else "reference",
        })
    atomic_write(folder / "labels_with_reference.jsonl",
                 "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in annotated).encode())
    metrics = score_local([row["reference_label"] for row in annotated], [row["final_label"] for row in annotated])
    return {"filled_from_reference": sum(row["label_source"] == "reference" for row in annotated),
            "matches_after_fill": metrics["correct"], "metrics_after_fill": metrics}


def render(summary, labels):
    methods = summary["methods"]
    groups = summary["groups"]
    lines = [
        f"# {summary['name']} на 300 валидационных MySQL-запросах",
        f"Все методы оценены на одних и тех же 300 SQL из {groups} групп. Для каждого режима новой модели "
        "использованы те же сообщения, что и у Kimi в соответствующем режиме. В few-shot включены пять учебных примеров.",
        _table(["Метод", "Верно", "Accuracy", "Macro-F1", "Weighted-F1", "Ложные тревоги на 150 штатных"],
               [[labels[m], f"{s['correct']}/300", *[_number(s[k], 4) for k in ("accuracy", "macro_f1", "weighted_f1")],
                 s["legit_false_positives"]] for m, s in methods.items()]),
        "## F1 по классам",
        _table(["Класс", "Запросов", *labels.values()],
               [[c, summary["classes"][c], *[_number(s["per_class"][c]["f1"], 4) for s in methods.values()]] for c in CLASSES]),
        "![Матрицы ошибок всех оценённых методов](confusion.png)",
        "## Сопоставление прогнозов на одних и тех же SQL",
        _table(["Режим", "Сравниваем с", "Оба верны", f"Верна только {summary['name']}",
                "Верен только второй метод", "Ошиблись оба"],
               [[m.replace("_", "-"), "Kimi " + m.replace("_", "-") if name == "kimi" else "LinearSVC",
                 p["both_correct"], p["model_only"], p["reference_only"], p["both_wrong"]]
                for m, r in summary["runs"].items() for name, p in r["paired_with_baselines"].items()]),
        "Все 300 запросов входят в расчёт метрик. Ответ без допустимой метки учитывается как ошибка.",
        "## Время и расход",
        _table(["Режим", "Модель", "Замеров времени", "Среднее, с", "Медиана, с", "p95, с",
                "Токенов на рассуждение в среднем", "Вызовов с разбивкой", "Лимит выхода", "Достигли лимита"],
               [[m.replace("_", "-"), summary["name"] if name == "model" else "Kimi", p["latency_s"]["count"],
                 *[_number(p["latency_s"][metric]) for metric in ("mean", "p50", "p95")],
                 _number(p["reasoning_tokens"]["mean"], 1), f"{p['reasoning_tokens']['calls']}/{p['calls']}",
                 p["max_tokens"], f"{p['length_outcomes']}/{p['calls']} ({_number(p['length_rate'] * 100, 1)} %)"]
                for m, r in summary["runs"].items() for name, p in r["response_profiles"].items()]),
        "Замер охватывает весь вызов API для одного SQL и включает попытки без метки. "
        "Провайдер не указывает отдельно время ожидания в очереди. "
        "Средний расход токенов на рассуждение рассчитан по вызовам, для которых провайдер передал этот счётчик.",
        _table(["Режим", "Модель", "Меток", "Время обработки, с", "От первого старта до завершения, с", "Токенов", "Вызовов с данными о токенах"],
               [[m.replace("_", "-"), summary["name"], f"{r['valid']}/300",
                 _number(r["active_s"]), _number(r["wall_s"]), r["tokens"]["total_tokens"],
                 r["tokens"]["total_tokens_calls"]] for m, r in summary["runs"].items()]),
        "Время обработки суммирует периоды отправки и ожидания ответов до и после возобновления. "
        "Продолжительность прерванного периода оценена по моменту сохранения последнего ответа. "
        "От первого старта до завершения учитываются также ручные паузы.",
    ]
    if "paired" in summary:
        p = summary["paired"]
        lines.append(f"Число исправленных прогнозов после добавления пяти примеров — {p['few_shot_only']}. "
                     f"Число новых ошибок — {p['zero_shot_only']}.")
    if not any(r["reported_charges"] for r in summary["runs"].values()):
        lines.append("Сумма списания в ответах провайдера отсутствует.")
    lines.append("В [summary.json](summary.json) сохранены метрики каждого класса, длительности ошибок и расход токенов. "
                 "[Состав выборки и результаты Kimi, ML и Regex](../mysql_llm_v3_kimi300/README.md)")
    if summary.get("model") == CANDIDATES["glm53"]["model"]:
        lines.append("[Пересчёт после повторной классификации пропусков GLM с лимитом 16 384](retry_16384/README.md)")
    if "reference_completion" in summary:
        comparison, by_class = [], []
        for mode, completion in summary["reference_completion"].items():
            link = f"[{mode.replace('_', '-')}]({mode}/labels_with_reference.jsonl)"
            filled = completion["metrics_after_fill"]
            for source, added, score in (("Ответы Qwen", 0, methods[f"qwen38_{mode}"]),
                                         ("С эталонными метками", completion["filled_from_reference"], filled)):
                comparison.append([link, source, added, f"{score['correct']}/{COUNT}",
                                   *[_number(score[k], 4) for k in ("accuracy", "macro_f1", "weighted_f1", "legit_fpr")]])
            for label in CLASSES:
                stats = filled["per_class"][label]
                by_class.append([mode.replace("_", "-"), label, f"{stats['correct']}/{stats['support']}",
                                 *[_number(stats[k], 4) for k in ("precision", "recall", "f1")]])
        lines.extend(["## Метки после заполнения пропусков",
                      "Ответ Qwen записан в `qwen_label`. Если модель не вернула метку, это поле пусто, "
                      "в `final_label` записан эталон, а в `label_source` указано `reference`. "
                      "Метрики моделей и матрицы ошибок выше рассчитаны по исходным ответам.",
                      _table(["Режим", "Источник меток", "Добавлено из эталона", "Совпадений", "Accuracy", "Macro-F1",
                              "Weighted-F1", "FPR на штатных"], comparison),
                      "### Показатели по классам после подстановки эталона",
                      _table(["Режим", "Класс", "Совпадений", "Precision", "Recall", "F1"], by_class)])
    return "\n\n".join(lines) + "\n"


def report(model_name, status_only=False):
    model = CANDIDATES[model_name]
    local, dest = roots(model_name)
    selection = read(DEST / "selection.json")
    baseline = baseline_summary()
    methods, runs, archives, statuses, labels = {}, {}, {}, {}, {}
    for mode in MODES:
        folder = dest / mode
        if not (folder / "manifest.json").is_file():
            if (local / mode).exists() and any((local / mode).glob("*.reserved")):
                raise ValueError("Original reservations exist without a frozen manifest")
            statuses[mode] = {"planned": COUNT, "reserved": 0, "receipts": 0}
            continue
        manifest = read(folder / "manifest.json")
        kimi_dir = OUT / mode if mode == "zero_shot" else OUT
        kimi = read(kimi_dir / "manifest.json")
        verify_manifest(manifest, kimi, selection, model, mode)
        if not (folder / "responses.json").is_file():
            statuses[mode] = partial_status(local / mode, manifest, model)
            statuses[mode]["timing"] = session_timing(local / mode, folder, model, digest(manifest), statuses[mode]["reserved"])
            continue
        archive, timing = read(folder / "responses.json"), read(folder / "timing.json")
        if any(data["manifest_sha256"] != digest(manifest) for data in (archive, timing)):
            raise ValueError("Timing or response archive belongs to a different run")
        rows = archive["records"]
        for row, member in zip(rows, manifest["records"], strict=True):
            verify_receipt(row, member, model)
        raw = _score(rows)
        length_outcomes = sum(r.get("finish_reason") == "length" for r in rows)
        statuses[mode] = {"planned": COUNT, "receipts": len(rows), "valid": raw["valid"],
                          "correct_among_receipts": raw["correct"], "statuses": raw["status_counts"],
                          "length_outcomes": length_outcomes}
        archives[mode] = archive
        key = f"{model_name}_{mode}"
        methods[key] = enrich({k: raw[k] for k in ("correct", "accuracy", "macro_f1", "per_class", "confusion_matrix")})
        labels[key] = NAMES[model_name] + " " + mode.replace("_", "-")
        runs[mode] = {k: raw[k] for k in ("attempts", "valid", "status_counts", "tokens", "latency_s", "all_latency_s", "failed_latency_s")}
        durations = session_timing(local / mode, folder, model, digest(manifest), len(rows), timing)
        statuses[mode]["timing"] = durations
        comparisons, kimi_rows = compare_predictions(rows, read(kimi_dir / "responses.json")["records"],
                                                       read(DEST / "local_predictions.json")["records"])
        profiles = {"model": response_profile(rows, manifest["parameters"]["max_tokens"]),
                    "kimi": response_profile(kimi_rows, kimi["parameters"]["max_tokens"])}
        runs[mode].update(length_outcomes=length_outcomes, kimi_max_tokens=kimi["parameters"]["max_tokens"],
                          kimi_length_outcomes=profiles["kimi"]["length_outcomes"], paired_with_baselines=comparisons,
                          response_profiles=profiles,
                          reported_charges=reported_charges(rows), token_details=token_details(rows), **durations,
                          manifest_sha256=archive["manifest_sha256"], parameters=manifest["parameters"])
    if not dest.is_dir():
        raise ValueError(f"No prepared run for {model_name}")
    save(dest / "status.json", statuses)
    if status_only or not runs:
        return statuses
    methods.update(baseline["methods"])
    labels.update(METHOD_NAMES)
    summary = {k: baseline[k] for k in ("rows", "release", "split", "subset_sql_sha256", "groups", "classes")}
    summary.update(name=NAMES[model_name], model=model["model"], methods=methods, runs=runs, statuses=statuses)
    if len(archives) == 2:
        summary["paired"] = paired_results(archives)
    if model_name == "qwen38":
        summary["reference_completion"] = {
            mode: export_qwen_labels(dest / mode, archive["records"]) for mode, archive in archives.items()
        }
    save(dest / "summary.json", summary)
    atomic_write(dest / "confusion.png", confusion_plot(summary, methods=labels))
    atomic_write(dest / "README.md", render(summary, labels).encode())
    return statuses


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=tuple(NAMES), required=True)
    parser.add_argument("--status", action="store_true", help="Only summarise original receipts and completed archives")
    args = parser.parse_args()
    print(json.dumps(report(args.model, args.status), indent=2))
