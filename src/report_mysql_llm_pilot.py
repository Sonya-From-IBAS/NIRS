"""Compare paired five-class LLM predictions including calls without a usable answer."""
from collections import Counter
from math import comb, floor


CLASSES = ("legit", "sqli", "privilege", "exfiltration", "obfuscated")
MODES = ("zero_shot", "few_shot")
REVISIONS = ("revision_1", "revision_2")
NAMES = {"zero_shot": "Zero-shot", "few_shot": "Few-shot",
         "revision_1": "Первая редакция", "revision_2": "Вторая редакция"}
EMPTY = "no_answer"


def _latency(values):
    ordered = sorted(v for v in values if v is not None)
    if not ordered:
        return {"count": 0, "p50": None, "p95": None}

    def percentile(rate):
        rank = (len(ordered) - 1) * rate
        low = floor(rank)
        high = min(low + 1, len(ordered) - 1)
        return ordered[low] + (ordered[high] - ordered[low]) * (rank - low)

    return {"count": len(ordered), "p50": percentile(.50), "p95": percentile(.95)}


def _score(rows):
    columns = (*CLASSES, EMPTY)
    cm = {truth: dict.fromkeys(columns, 0) for truth in CLASSES}
    for row in rows:
        actual = row["expected"]
        status = row["status"]
        if actual not in CLASSES or status not in {"ok", "api_error", "invalid_response"}:
            raise ValueError("Unexpected target class or API status")
        prediction = row["label"] if status == "ok" else EMPTY
        if status == "ok" and prediction not in CLASSES:
            raise ValueError("Successful response lacks a valid class")
        cm[actual][prediction] += 1
    classes = {}
    for label in CLASSES:
        observed = sum(cm[label].values())
        predicted = sum(cm[actual][label] for actual in CLASSES)
        tp = cm[label][label]
        classes[label] = {
            "support": observed, "correct": tp, "predicted": predicted,
            "precision": tp / predicted if predicted else None,
            "recall": tp / observed if observed else None,
            "f1": 2 * tp / (observed + predicted) if observed + predicted else 0.0,
        }
    valid = [r for r in rows if r["status"] == "ok"]
    correct = sum(c["correct"] for c in classes.values())
    quantities = {}
    for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
        known = [r["usage"][key] for r in rows if (r.get("usage") or {}).get(key) is not None]
        quantities[key] = sum(known) if known else None
        quantities[f"{key}_calls"] = len(known)
    return {
        "attempts": len(rows), "valid": len(valid), "correct": correct, "accuracy": correct / len(rows),
        "macro_f1": sum(c["f1"] for c in classes.values()) / len(CLASSES),
        "per_class": classes, "confusion_matrix": cm,
        "status_counts": dict(Counter(r["status"] for r in rows)), "tokens": quantities,
        "latency_s": _latency(r["elapsed_s"] for r in valid),
        "all_latency_s": _latency(r["elapsed_s"] for r in rows),
        "failed_latency_s": _latency(r["elapsed_s"] for r in rows if r["status"] != "ok"),
    }


def summarize(records, wall_s, *, modes=MODES):
    """Non-OK calls count as misses; pair both modes by id, input hash and truth."""
    indexed = {mode: {} for mode in modes}
    for row in records:
        entries = indexed[row["mode"]]
        if row["id"] in entries:
            raise ValueError("Duplicate observation for a mode")
        entries[row["id"]] = row
    first, second = (indexed[mode] for mode in modes)
    if not first or first.keys() != second.keys():
        raise ValueError("Both modes must have one recorded outcome for every pilot observation")
    if len({r["sql_sha256"] for r in first.values()}) != len(first):
        raise ValueError("Repeated SQL fingerprint in the pilot")
    pairs = {"both_correct": 0, "both_wrong": 0, "fixed": 0, "regressed": 0,
             "fixed_ids": [], "regressed_ids": []}
    for key in sorted(first):
        a, b = first[key], second[key]
        if a["sql_sha256"] != b["sql_sha256"] or a["expected"] != b["expected"]:
            raise ValueError("Paired responses refer to different SQL or targets")
        x = a["status"] == "ok" and a["label"] == a["expected"]
        y = b["status"] == "ok" and b["label"] == b["expected"]
        case = {(False, True): "fixed", (True, False): "regressed",
                (True, True): "both_correct", (False, False): "both_wrong"}[x, y]
        pairs[case] += 1
        if x != y:
            pairs[case + "_ids"].append(key)
    n = pairs["fixed"] + pairs["regressed"]
    k = min(pairs["fixed"], pairs["regressed"])
    pairs["mcnemar_exact_p"] = min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2**n)
    return {"unique_sql": len(first), "wall_s": wall_s,
            "by_mode": {m: _score(list(entries.values())) for m, entries in indexed.items()}, "paired": pairs}


def summarize_revisions(records, wall_s):
    """Compare revision 2 against revision 1 using the same few-shot examples."""
    return summarize(records, wall_s, modes=REVISIONS)


def _number(value, digits=2):
    return "—" if value is None else f"{value:.{digits}f}".replace(".", ",")


def _table(headers, rows):
    return "\n".join("| " + " | ".join(map(str, row)) + " |"
                     for row in [headers, ["---"] * len(headers), *rows])


def _outcome(row):
    if row["status"] != "ok":
        return row["status"]
    reason = " ".join((row.get("reason") or "").split())
    if row.get("sql"):
        reason = reason.replace(" ".join(row["sql"].split()), "[SQL]")
    reason = reason.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace("|", "&#124;")
    return f"`{row['label']}` — {reason}"


def render(summary, records):
    sections = ["# Парный пилот zero-shot и few-shot на MySQL v3",
                f"Оба промпта оценены на одних и тех же {summary['unique_sql']} SQL обучающей части. "
                f"Весь прогон занял {_number(summary['wall_s'])} с. Полное сравнение с ML и Regex "
                "проводится на отдельной валидационной выборке."]
    return _render(summary, records, MODES, sections, "При добавлении примеров")


def render_revisions(summary, records):
    sections = ["# Сравнение двух редакций инструкции MySQL v3",
                f"На {summary['unique_sql']} новых запросах из обучения проверены первая и вторая редакции. "
                "Обеим переданы одни и те же пять few-shot примеров в том же порядке. "
                f"Прогон занял {_number(summary['wall_s'])} с. Итоговое качество на валидации "
                "оценивается отдельно."]
    return _render(summary, records, REVISIONS, sections, "При переходе на вторую редакцию")


def _render(summary, records, modes, sections, comparison):
    """Render metrics and both model reasons on every SQL with a mismatch."""
    by_mode, paired = summary["by_mode"], summary["paired"]
    first, second = (NAMES[m] for m in modes)
    rows = []
    for mode in modes:
        m = by_mode[mode]
        t = m["tokens"]
        rows.append([NAMES[mode], f"{m['correct']}/{m['attempts']}", m["valid"], _number(m["macro_f1"], 4),
                     _number(m["latency_s"]["p50"]), _number(m["latency_s"]["p95"]),
                     t["prompt_tokens"] if t["prompt_tokens"] is not None else "—",
                     t["completion_tokens"] if t["completion_tokens"] is not None else "—",
                     t["total_tokens"] if t["total_tokens"] is not None else "—",
                     t["total_tokens_calls"]])
    sections.extend([_table(["Промпт", "Верно", "Валидные ответы", "Macro-F1", "Медиана, с", "p95, с",
                             "Входные токены", "Выходные токены", "Всего токенов", "Вызовы с расходом"], rows),
                     "В знаменатель входят все попытки. Ошибка API или формата даёт пропуск эталонного "
                     "класса. Время в таблице относится к валидным ответам. Расход суммируется "
                     "по вызовам, для которых его сообщил провайдер."])
    per_class = []
    for label in CLASSES:
        pair = [by_mode[mode]["per_class"][label] for mode in modes]
        per_class.append([f"`{label}`", pair[0]["support"],
                          pair[0]["correct"], pair[1]["correct"], *[_number(m["f1"], 3) for m in pair]])
    suffixes = [("· " + name) if modes == REVISIONS else name.lower() for name in (first, second)]
    sections.extend(["## Результаты по классам",
                     _table(["Класс", "Запросов", *[f"Верно {s}" for s in suffixes],
                             *[f"F1 {s}" for s in suffixes]], per_class),
                     f"{comparison} исправлено {paired['fixed']} ответов, добавлено "
                     f"{paired['regressed']} ошибок. Оба промпта верны в {paired['both_correct']} случаях "
                     f"и оба ошиблись в {paired['both_wrong']}."])
    if modes == REVISIONS:
        for mode in modes:
            cm = by_mode[mode]["confusion_matrix"]
            matrix = [[label, *[cm[label][column] for column in (*CLASSES, EMPTY)]] for label in CLASSES]
            sections.extend([f"### Матрица ошибок · {NAMES[mode].lower()}",
                             _table(["Эталон / прогноз", *CLASSES, "Без ответа"], matrix)])
    indexed = {(r["id"], r["mode"]): r for r in records}
    errors = []
    for key in sorted({r["id"] for r in records}):
        a, b = (indexed[key, m] for m in modes)
        if any(r["status"] != "ok" or r["label"] != r["expected"] for r in (a, b)):
            errors.append([key, a["expected"], _outcome(a), _outcome(b)])
    if errors:
        sections.extend(["## Ответы модели на запросах с ошибками",
                         _table(["ID", "Эталон", first, second], errors)])
    return "\n\n".join(sections) + "\n"
