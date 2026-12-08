"""Publish a paired comparison against the archived GPT-OSS revision 2 responses."""
import json
from pathlib import Path

from mysql_ml_tuning import atomic_write
from report_mysql_llm_pilot import CLASSES, _number, _table, summarize
from run_mysql_llm_pilot import digest
from smoke_mysql_llm_v3 import save


MODELS = ("gptoss120", "kimi31pro")
NAMES = ("GPT-OSS-120B", "Kimi K3.1 Pro")
PAIR_FIELDS = ("group_id", "expected", "sql_sha256", "messages_sha256")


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


def _compare_inputs(reference, rows):
    if reference.keys() != rows.keys():
        raise ValueError("Observation IDs differ from the frozen baseline cohort")
    for key, row in rows.items():
        for field in PAIR_FIELDS:
            if row[field] != reference[key][field]:
                raise ValueError(f"{field} differs from revision_2 for observation {key}")


def _paired_details(baseline, candidate):
    counts = {label: dict.fromkeys(("both_correct", "gptoss120_only", "kimi31pro_only", "both_wrong"), 0)
              for label in CLASSES}
    disagreements = []
    for key in sorted(baseline):
        a, b = baseline[key], candidate[key]
        expected = a["expected"]
        first, second = [row["label"] if row["status"] == "ok" else row["status"] for row in (a, b)]
        case = {(True, True): "both_correct", (True, False): "gptoss120_only",
                (False, True): "kimi31pro_only", (False, False): "both_wrong"}[first == expected, second == expected]
        counts[expected][case] += 1
        if first != second:
            disagreements.append({"id": key, "expected": expected, "gptoss120": first, "kimi31pro": second})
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
    if manifest["model"] != "hf:moonshotai/Kimi-K3.1-Pro":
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
