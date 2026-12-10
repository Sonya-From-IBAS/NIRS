"""Summarize paired Kimi prompt variants from verified offline receipts."""

from collections import Counter
from math import comb
from statistics import median

from mysql_ml_evaluation import class_metrics
from report_mysql_llm_pilot import CLASSES, _score
from report_mysql_ml_v3 import fraction, number, table


VARIANTS = ("sql_only", "with_candidates")
VARIANT_NAMES = {"sql_only": "SQL", "with_candidates": "SQL + два кандидата ML"}
ML_CASES = {
    "ml_correct": "Первый ответ ML верен",
    "second_is_truth": "Верен второй вариант ML",
    "truth_outside_top2": "Эталон вне двух вариантов ML",
}


def _ml_case(member):
    first, second = member["candidates"]
    expected = member["expected"]
    if expected == first:
        return "ml_correct"
    return "second_is_truth" if expected == second else "truth_outside_top2"


def _index_members(manifest):
    rows = manifest["records"]
    members = {member["id"]: member for member in rows}
    if (not rows or len(members) != len(rows)
            or len({member["sql_sha256"] for member in rows}) != len(rows)
            or len({member["group_id"] for member in rows}) != len(rows)):
        raise ValueError("Expected distinct queries, unique groups and unique IDs")
    for member in rows:
        if (member["expected"] not in CLASSES
                or len(member["candidates"]) != 2 or len(set(member["candidates"])) != 2
                or any(label not in CLASSES for label in member["candidates"])
                or set(member["messages_sha256"]) != set(VARIANTS)):
            raise ValueError(f"Invalid manifest candidate classes or inputs for ID {member['id']}")
    return members


def _align(members, archives):
    aligned = {}
    for variant in VARIANTS:
        rows = {}
        for row in archives.get(variant, []):
            key = row["id"]
            if key not in members or key in rows:
                raise ValueError(f"Unexpected or repeated receipt for {variant}, ID {key}")
            member = members[key]
            if (row["variant"] != variant
                    or any(row[field] != member[field]
                           for field in ("sql_sha256", "group_id", "expected", "candidates"))
                    or row["messages_sha256"] != member["messages_sha256"][variant]):
                raise ValueError(f"Receipt differs from {variant} manifest for ID {key}")
            valid = row["status"] == "ok"
            if (row["status"] not in ("ok", "api_error", "invalid_response")
                    or (valid and (row.get("label") not in CLASSES or not row["reason_present"]
                                   or row["reason_chars"] <= 0))
                    or row["label_source"] != ("kimi" if valid else "ml_fallback")
                    or row["final_label"] != (row["label"] if valid else member["candidates"][0])):
                raise ValueError(f"Inconsistent answer or fallback for {variant}, ID {key}")
            rows[key] = row
        aligned[variant] = rows
    return aligned


def _raw_correct(row):
    return row["status"] == "ok" and row["label"] == row["expected"]


def _measure(rows):
    raw = _score(rows) if rows else None
    observed_f1 = [item["f1"] for item in raw["per_class"].values() if item["support"]] if raw else []
    final = class_metrics([r["expected"] for r in rows], [r["final_label"] for r in rows]) if rows else None
    reasons = [r["reason_chars"] for r in rows if r["status"] == "ok"]
    wrong_ml = [r for r in rows if r["expected"] != r["candidates"][0]]
    outside = [r for r in rows if r["expected"] not in r["candidates"]]
    return {
        "raw": raw, "with_fallback": final, "attempted": len(rows),
        "macro_f1_observed_classes": sum(observed_f1) / len(observed_f1) if observed_f1 else None,
        "fallback_count": sum(r["label_source"] == "ml_fallback" for r in rows),
        "invalid_answer_types": dict(Counter(r.get("format_issue") or r.get("finish_reason") or "unknown"
                                             for r in rows if r["status"] == "invalid_response")),
        "valid_reasons": len(reasons), "median_reason_chars": median(reasons) if reasons else None,
        "wrong_ml_count": len(wrong_ml), "outside_top2_count": len(outside),
        "correct_when_ml_wrong": sum(_raw_correct(r) for r in wrong_ml),
        "correct_when_outside_top2": sum(_raw_correct(r) for r in outside),
        "matched_wrong_ml_first": sum(r["status"] == "ok" and r["label"] == r["candidates"][0]
                                      for r in wrong_ml),
    }


def _paired(pairs, correct):
    results = [(x["id"], correct(x), correct(y)) for x, y in pairs]
    fixed = [i for i, x, y in results if y and not x]
    regressed = [i for i, x, y in results if x and not y]
    changed = len(fixed) + len(regressed)
    return {
        "rows": len(results),
        "baseline_correct": sum(x for _, x, _ in results),
        "candidate_correct": sum(y for _, _, y in results),
        "both_correct": sum(x and y for _, x, y in results),
        "both_wrong": sum(not x and not y for _, x, y in results),
        "fixed": len(fixed), "regressed": len(regressed),
        "fixed_ids": fixed, "regressed_ids": regressed,
        "mcnemar_exact_p": (min(1.0, sum(comb(changed, i) for i in range(min(len(fixed), len(regressed)) + 1))
                                 / 2 ** (changed - 1)) if changed else None),
    }


def summarize(manifest, archives):
    members = _index_members(manifest)
    aligned = _align(members, archives)
    baseline, candidate = (aligned[variant] for variant in VARIANTS)
    pairs = [(baseline[key], candidate[key]) for key in sorted(baseline.keys() & candidate.keys())]
    by_case = {name: _paired([(x, y) for x, y in pairs if _ml_case(members[x["id"]]) == name], _raw_correct)
               for name in ML_CASES}
    return {
        "rows": len(members), "completed_pairs": len(pairs),
        "class_counts": dict(Counter(row["expected"] for row in members.values())),
        "ml_case_counts": dict(Counter(_ml_case(row) for row in members.values())),
        "variants": {variant: _measure(list(rows.values())) for variant, rows in aligned.items()},
        "paired": _paired(pairs, _raw_correct),
        "paired_with_fallback": _paired(pairs, lambda r: r["final_label"] == r["expected"]),
        "paired_by_ml_case": by_case,
        "regressions_to_wrong_ml_first": sum(_raw_correct(x) and y["status"] == "ok"
                                            and y["expected"] != y["candidates"][0]
                                            and y["label"] == y["candidates"][0] for x, y in pairs),
    }


def _mode_row(variant, item, planned):
    raw = item["raw"] or {}
    failures = raw.get("status_counts", {})
    attempts = item["attempted"]
    fallback = item["with_fallback"] or {}
    return [
        VARIANT_NAMES[variant], fraction(attempts, planned),
        fraction(raw.get("valid", 0), attempts), fraction(raw.get("correct", 0), attempts),
        number(item["macro_f1_observed_classes"], 4), failures.get("invalid_response", 0), failures.get("api_error", 0),
        item["fallback_count"], fraction(fallback.get("correct", 0), attempts),
        number(raw.get("all_latency_s", {}).get("p50")), raw.get("tokens", {}).get("total_tokens") or "—",
    ]


def _risk_row(variant, item):
    return [
        VARIANT_NAMES[variant], fraction(item["correct_when_ml_wrong"], item["wrong_ml_count"]),
        fraction(item["matched_wrong_ml_first"], item["wrong_ml_count"]),
        fraction(item["correct_when_outside_top2"], item["outside_top2_count"]),
        number(item["median_reason_chars"], 0),
    ]


def render(summary):
    rows, completed = summary["rows"], summary["completed_pairs"]
    variants = summary["variants"]
    paired = summary["paired"]
    sections = [
        "# Парный пилот Kimi с кандидатами ML",
        "Обе версии получают один и тот же SQL, одну системную инструкцию и те же пять примеров few-shot. "
        "Во второй версии добавлены два класса от LinearSVC. Kimi может выбрать любой из пяти классов. "
        "Представление результата содержит метку и краткое обоснование по SQL.",
        f"Пилот подготовлен на {rows} запросах из разных учебных групп, которые порог LinearSVC направил на проверку. "
        f"Получено {completed} полных пар ответов. Состав выборки и хеши входов зафиксированы заранее.",
        "## Метрики и формат ответа",
        "Корректный по формату ответ содержит класс и непустое обоснование. При техническом сбое или неверном "
        "формате итоговый детектор выдаёт класс ML и отмечает источник `ml_fallback`. "
        "Верные ответы Kimi и качество после возврата к ML приведены в отдельных столбцах. "
        "Macro-F1 в таблице усреднён по классам, представленным в выборке. Повышение привилегий "
        "в пилоте отсутствует. Показатель по всем пяти классам сохранён в сводке.",
        table(["Вход Kimi", "Обработано", "Принято по формату", "Верно у Kimi", "Macro-F1 по наблюдаемым классам",
               "Сбои формата", "Ошибки API", "Возвраты к ML", "Верно с возвратами", "Медиана, с", "Токены"],
              [_mode_row(key, item, rows) for key, item in variants.items()]),
        "## Эффект передачи кандидатов",
        f"После добавления кандидатов неверные ответы стали верными в {paired['fixed']} случаях. "
        f"Верные сменились неверными в {paired['regressed']} случаях. "
        "Число переходов от правильного ответа Kimi к ошибочному первому классу ML — "
        f"{summary['regressions_to_wrong_ml_first']}.",
        table(["Ответ ML", "Пар", "Верно с SQL", "Верно с кандидатами", "Исправлено", "Ухудшено"],
              [[ML_CASES[key], item["rows"], item["baseline_correct"], item["candidate_correct"],
                item["fixed"], item["regressed"]]
               for key, item in summary["paired_by_ml_case"].items()]),
        table(["Вход Kimi", "Верно при ошибке ML", "Повторила ошибочный первый класс ML",
               "Верно вне двух вариантов ML", "Медиана символов в обосновании"],
              [_risk_row(key, item) for key, item in variants.items()]),
        "Результаты относятся к учебной выборке с целевым отбором спорных случаев. "
        "Выбранный формат предстоит отдельно проверить на новых группах после фиксации конфигурации.",
        "[Манифест выборки и входов](manifest.json) · [Сводка и матрицы ошибок](summary.json) · "
        "[Архив ответов](responses.json)",
    ]
    return "\n\n".join(sections) + "\n"
