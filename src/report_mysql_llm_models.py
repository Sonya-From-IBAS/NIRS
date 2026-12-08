"""Publish paired comparisons of models and prompt revisions on the frozen MySQL pilot."""
import json
from pathlib import Path

from mysql_ml_tuning import atomic_write
from report_mysql_llm_pilot import CLASSES, _number, _table, summarize
from run_mysql_llm_pilot import digest
from smoke_mysql_llm_v3 import save


MODELS = ("gptoss120", "kimi31pro")
NAMES = ("GPT-OSS-120B", "Kimi K3.1 Pro")
PAIR_FIELDS = ("group_id", "expected", "sql_sha256", "messages_sha256")
KIMI_REVISIONS = ("revision_2", "revision_3")
KIMI_MODEL = "hf:moonshotai/Kimi-K3.1-Pro"


def _index(rows, *, revision_manifest=False):
    indexed = {}
    for row in rows:
        key = row["id"]
        if type(key) is not int or key in indexed:
            raise ValueError(f"Invalid or duplicate observation ID: {key!r}")
        if revision_manifest:
            row = dict(row, messages_sha256=row["messages_sha256"]["revision_2"])
        indexed[key] = row
    return indexed


def _compare_inputs(reference, rows, fields=PAIR_FIELDS):
    if reference.keys() != rows.keys():
        raise ValueError("Observation IDs differ from the frozen baseline cohort")
    for key, row in rows.items():
        for field in fields:
            if row[field] != reference[key][field]:
                raise ValueError(f"{field} differs from the frozen input for observation {key}")


def _prediction(row):
    return row["label"] if row["status"] == "ok" else row["status"]


def _paired_details(baseline, candidate, modes=MODELS):
    a_mode, b_mode = modes
    counts = {label: dict.fromkeys(("both_correct", a_mode + "_only", b_mode + "_only", "both_wrong"), 0)
              for label in CLASSES}
    disagreements = []
    for key in sorted(baseline):
        a, b = baseline[key], candidate[key]
        expected = a["expected"]
        first, second = _prediction(a), _prediction(b)
        case = {(True, True): "both_correct", (True, False): a_mode + "_only",
                (False, True): b_mode + "_only", (False, False): "both_wrong"}[first == expected, second == expected]
        counts[expected][case] += 1
        if first != second:
            disagreements.append({"id": key, "expected": expected, a_mode: first, b_mode: second})
    return counts, disagreements


def _render(summary):
    scores = summary["by_mode"]
    paired = summary["paired"]
    wall_s = summary["wall_s"]
    sections = [
        "# Сравнение GPT-OSS-120B и Kimi K3.1 Pro на MySQL v3",
        f"Обе модели получили одни и те же {summary['unique_sql']} SQL обучающей выборки, "
        "вторую редакцию инструкции и пять одинаковых размеченных примеров. "
        "Ответы GPT-OSS-120B взяты из предыдущего прогона.",
        _table(["Модель", "Верно", "Доля верных, %", "Macro-F1", "Валидные ответы"],
               [[name, f"{s['correct']}/{s['attempts']}", _number(100 * s["accuracy"], 1),
                 _number(s["macro_f1"], 3), s["valid"]]
                for name, s in zip(NAMES, scores.values(), strict=True)]),
        f"Обе модели дали верный класс на {paired['both_correct']} запросах, только GPT-OSS-120B "
        f"на {paired['regressed']}, только Kimi на {paired['fixed']}. "
        f"Обе пропустили эталонный класс на {paired['both_wrong']} запросах. "
        "Ошибка API или формата ответа учитывается как пропуск.",
        "## Результаты по классам",
    ]
    class_rows = []
    for label, p in paired["by_class"].items():
        a, b = [scores[m]["per_class"][label] for m in MODELS]
        class_rows.append([label, a["support"], a["correct"], b["correct"], p["both_correct"],
                           p["gptoss120_only"], p["kimi31pro_only"], p["both_wrong"]])
    sections.append(_table(["Эталон", "Запросов", "Верно GPT-OSS", "Верно Kimi", "Обе верны",
                            "Только GPT-OSS", "Только Kimi", "Обе ошиблись"], class_rows))
    sections.append("## Время и расход токенов")
    timings = []
    for mode, name in zip(MODELS, NAMES, strict=True):
        score = scores[mode]
        latency, tokens = score["latency_s"], score["tokens"]
        amounts = [tokens[field] if tokens[field] is not None else "—"
                   for field in ("prompt_tokens", "completion_tokens", "total_tokens")]
        timings.append([name, latency["count"], _number(latency["p50"]), _number(latency["p95"]),
                        *amounts, tokens["total_tokens_calls"]])
    sections.append(_table(["Модель", "Замеров", "Медиана, с", "p95, с", "Токенов на входе",
                            "Токенов на выходе", "Всего токенов", "Вызовов с расходом"], timings))
    elapsed = (f" Весь прогон Kimi занял {_number(wall_s)} с." if wall_s is not None else
               " Общее время прогона Kimi не измерено.")
    sections.append("Задержка измерена по запросам с валидным ответом. "
                    "Расход суммируется по вызовам, для которых его сообщил провайдер." + elapsed)
    sections.append("## Расхождения в ответах")
    differences = paired["disagreements"]
    if differences:
        sections.append(_table(["ID", "Эталон", *NAMES],
                               [[d["id"], d["expected"], *(d[m] for m in MODELS)] for d in differences]))
    else:
        sections.append("Обе модели дали одинаковые ответы на всех запросах.")
    return "\n\n".join(sections) + "\n"


def publish_kimi(folder, baseline_folder, manifest, records, wall_s):
    """Validate all 20 message hashes, publish Kimi responses and paired scores, return the summary."""
    folder, baseline_folder = Path(folder), Path(baseline_folder)
    baseline_manifest = json.loads((baseline_folder / "manifest.json").read_text(encoding="utf-8"))
    archive = json.loads((baseline_folder / "responses.json").read_text(encoding="utf-8"))
    baseline_hash = digest(baseline_manifest)
    if archive["manifest_sha256"] != baseline_hash:
        raise ValueError("Archived responses refer to a different baseline manifest")
    reference = _index(baseline_manifest["records"], revision_manifest=True)
    if (len(reference) != 20 or baseline_manifest["release"] != "mysql-sql-only-v3"
            or baseline_manifest["split"] != "train" or baseline_manifest["model"] != "hf:openai/gpt-oss-120b"):
        raise ValueError("Expected the frozen 20-query GPT-OSS v3 training cohort")
    if manifest["model"] != KIMI_MODEL:
        raise ValueError("Expected the Kimi K3.1 Pro model")
    _compare_inputs(reference, _index(manifest["records"]))
    baseline = _index(r for r in archive["records"] if r["mode"] == "revision_2")
    candidate = _index(records)
    _compare_inputs(reference, baseline)
    _compare_inputs(reference, candidate)
    if any(row["mode"] != MODELS[1] for row in candidate.values()):
        raise ValueError("Expected only Kimi responses")

    public = [{k: v for k, v in candidate[i].items() if k not in ("content", "sql", "messages")}
              for i in sorted(candidate)]
    previous = [dict(row, mode=MODELS[0]) for row in baseline.values()]
    summary = summarize(previous + public, wall_s, modes=MODELS)
    by_class, disagreements = _paired_details(baseline, candidate)
    summary["paired"].update(by_class=by_class, disagreements=disagreements)
    summary["models"] = {mode: {k: m[k] for k in ("model", "parameters", "provider")}
                         for mode, m in zip(MODELS, (baseline_manifest, manifest), strict=True)}
    manifest_hash = digest(manifest)
    summary["manifest_sha256"] = {MODELS[0]: baseline_hash, MODELS[1]: manifest_hash}
    report = _render(summary)
    save(folder / "responses.json", {"records": public, "manifest_sha256": manifest_hash})
    save(folder / "summary.json", summary)
    atomic_write(folder / "README.md", report.encode("utf-8"))
    return summary


def _render_kimi_revision(summary):
    old, new = KIMI_REVISIONS
    scores = summary["by_mode"]
    paired = summary["paired"]
    metrics = []
    for mode, name in ((old, "Вторая"), (new, "Третья")):
        score = scores[mode]
        tokens, latency = score["tokens"], score["latency_s"]
        counts = [tokens[field] if tokens[field] is not None else "—"
                  for field in ("prompt_tokens", "completion_tokens", "total_tokens")]
        metrics.append([name, f"{score['correct']}/{score['attempts']}", score["valid"],
                        _number(score["macro_f1"], 3), _number(latency["p50"]), _number(latency["p95"]),
                        *counts, tokens["total_tokens_calls"]])
    by_class = []
    for label in CLASSES:
        a, b = [scores[mode]["per_class"][label] for mode in KIMI_REVISIONS]
        by_class.append([label, a["support"], a["correct"], b["correct"], _number(a["f1"], 3), _number(b["f1"], 3)])
    fixed_ids, regressed_ids = [", ".join(map(str, paired[key])) or "нет" for key in ("fixed_ids", "regressed_ids")]
    sections = [
        "# Сравнение второй и третьей редакций инструкции для Kimi K3.1 Pro",
        f"Обе редакции проверены на тех же {summary['unique_sql']} SQL обучающей выборки с одинаковыми "
        "демонстрациями и параметрами модели. При подготовке третьей редакции были известны ответы "
        "предыдущего прогона. Изменение метрик характеризует эти разобранные запросы. Для оценки "
        "переноса требуется проверка на новых данных.",
        _table(["Редакция", "Верно", "Валидные ответы", "Macro-F1", "Медиана, с", "p95, с",
                "Входные токены", "Выходные токены", "Всего токенов", "Вызовы с расходом"], metrics),
        "В знаменатель входят все запросы. Ошибка API или формата ответа считается пропуском. "
        "Задержка рассчитана по валидным ответам, токены суммированы по данным провайдера.",
        "## Изменения по запросам",
        f"Исправлений в третьей редакции — {paired['fixed']} (ID {fixed_ids}). "
        f"Новых ошибок — {paired['regressed']} (ID {regressed_ids}). Обе редакции совпали с эталоном "
        f"в {paired['both_correct']} случаях и пропустили его в {paired['both_wrong']}.",
        "## Результаты по классам",
        _table(["Эталон", "Запросов", "Верно во второй", "Верно в третьей", "F1 второй", "F1 третьей"], by_class),
        "## SQLi и обфускация",
        "В этих четырёх случаях источник подтвердил внедрение. Обфускация в источнике отдельно "
        "не размечалась. Метрики используют исходный класс `sqli`. Решение `obfuscated` расходится "
        "с этим эталоном, а оценка самого сокрытия требует отдельной разметки.",
        _table(["ID", "Эталон", "Вторая редакция", "Третья редакция"],
               [[r["id"], "sqli", r[old], r[new]] for r in paired["sqli_reference"]]),
    ]
    if summary["wall_s"] is not None:
        sections.insert(4, f"Полный прогон третьей редакции занял {_number(summary['wall_s'])} с.")
    if paired["disagreements"]:
        sections.extend(["## Все изменившиеся ответы",
                         _table(["ID", "Эталон", "Вторая редакция", "Третья редакция"],
                                [[r["id"], r["expected"], r[old], r[new]] for r in paired["disagreements"]])])
    return "\n\n".join(sections) + "\n"


def publish_kimi_revision(folder, baseline_folder, manifest, records, wall_s):
    """Compare revision 3 with archived Kimi revision 2 on the same 20 development SQL."""
    folder, baseline_folder = Path(folder), Path(baseline_folder)
    original = json.loads((baseline_folder / "manifest.json").read_text(encoding="utf-8"))
    archive = json.loads((baseline_folder / "responses.json").read_text(encoding="utf-8"))
    baseline_hash = digest(original)
    if archive["manifest_sha256"] != baseline_hash or manifest["baseline_manifest_sha256"] != baseline_hash:
        raise ValueError("Kimi baseline manifest hash differs from archived or candidate manifest reference")
    if (original["model"] != KIMI_MODEL or original["release"] != "mysql-sql-only-v3"
            or original["split"] != "train" or original["prompt_mode"] != "few_shot"):
        raise ValueError("Expected the frozen Kimi v3 training cohort and few-shot configuration")
    for key in ("model", "provider", "parameters", "prompt_mode", "demonstrations", "release", "split", "classes",
                "max_concurrency", "sdk_retries", "attempt_cap"):
        if original[key] != manifest[key]:
            raise ValueError(f"{key} differs between Kimi runs")
    if original["system_sha256"] == manifest["system_sha256"]:
        raise ValueError("Expected a new Kimi system instruction")
    reference, revised = _index(original["records"]), _index(manifest["records"])
    baseline, candidate = _index(archive["records"]), _index(records)
    if len(reference) != 20 or any(sum(r["expected"] == c for r in reference.values()) != 4 for c in CLASSES):
        raise ValueError("Expected the balanced 20-query Kimi development cohort")
    _compare_inputs(reference, revised, ("group_id", "expected", "sql_sha256"))
    _compare_inputs(reference, baseline)
    _compare_inputs(revised, candidate)
    for key, row in revised.items():
        if row["baseline_messages_sha256"] != baseline[key]["messages_sha256"]:
            raise ValueError(f"baseline_messages_sha256 differs from archived Kimi response for {key}")
        if row["messages_sha256"] == row["baseline_messages_sha256"]:
            raise ValueError(f"Expected new messages_sha256 for observation {key}")
    for row in (*baseline.values(), *candidate.values()):
        if row["mode"] != "kimi31pro":
            raise ValueError("Expected only kimi31pro receipts")
        if row.get("actual_model") is not None or row["status"] == "ok":
            if row.get("actual_model") not in (KIMI_MODEL, KIMI_MODEL.removeprefix("hf:")):
                raise ValueError("Unexpected actual_model in Kimi response")

    old, new = KIMI_REVISIONS
    combined = [dict(rows[key], mode=mode) for mode, rows in ((old, baseline), (new, candidate)) for key in sorted(rows)]
    summary = summarize(combined, wall_s, modes=KIMI_REVISIONS)
    by_class, differences = _paired_details(baseline, candidate, KIMI_REVISIONS)
    sqli_reference = [{"id": key, old: _prediction(baseline[key]), new: _prediction(candidate[key])}
                      for key in sorted(reference) if reference[key]["expected"] == "sqli"]
    summary["paired"].update(by_class=by_class, disagreements=differences, sqli_reference=sqli_reference)
    summary["model"] = {k: manifest[k] for k in ("model", "provider", "parameters")}
    manifest_hash = digest(manifest)
    summary["manifest_sha256"] = {old: baseline_hash, new: manifest_hash}
    fields = ("id", *PAIR_FIELDS, "mode", "status", "label", "reason", "elapsed_s", "usage", "actual_model", "finish_reason",
              "http_status", "error_type", "retry_after_s")
    public = [{k: candidate[key][k] for k in fields if k in candidate[key]} for key in sorted(candidate)]
    report = _render_kimi_revision(summary)
    save(folder / "responses.json", {"records": public, "manifest_sha256": manifest_hash})
    save(folder / "summary.json", summary)
    atomic_write(folder / "README.md", report.encode("utf-8"))
    return summary
