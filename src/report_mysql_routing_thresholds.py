"""Render operating points for the five-class MySQL detector."""

from report_mysql_ml_v3 import fraction, number, percent, table
from report_mysql_type_stage import CLASS_NAMES, MODEL_NAMES


SCORE_NAMES = {"top2_gap": "Разрыв между первым и вторым классом", "best_score": "Оценка первого класса"}
MODE_NAMES = {"global": "Общий порог", "by_predicted": "Два порога"}


def _count(value):
    return "—" if value is None else f"{value:,}".replace(",", "\u202f")


def _calls(stats):
    return f"{_count(stats['routed'])}/{_count(stats['rows'])} ({percent(stats['routed_fraction'])})"


def _threshold(value):
    return "без передачи" if value is None else number(value, 6)


def render(summary):
    thresholds, workpoints, errors, alternatives, replay = [], [], [], [], []
    reference = summary["reference_budget"]
    for model_key, model in summary["models"].items():
        name = MODEL_NAMES[model_key]
        baseline = model["baseline"]["kimi300"]
        replay.append([
            name, "Только ML", "0", fraction(baseline["correct"], baseline["rows"]),
            number(baseline["macro_f1"], 4), percent(baseline["legit_fpr"]), "—", "—", "—", "0",
        ])
        for budget, entry in model["budgets"].items():
            badge = f"**{budget} %**" if int(budget) == reference else f"{budget} %"
            policy = entry["policy"]
            limits = policy["thresholds"]
            thresholds.append([
                name, badge, SCORE_NAMES[policy["score"]], _threshold(limits["legit"]), _threshold(limits["other"]),
            ])
            for key, split in (("out_of_fold", "Удержанные фолды"), ("validation", "Валидация")):
                stats = entry[key]
                workpoints.append([
                    name, badge, split, _calls(stats), fraction(stats["captured_errors"], stats["errors"]),
                    fraction(stats["captured_false_legit"], stats["false_legit"]),
                    _count(stats["accepted_legit"]), _count(stats["incorrect_accepted_legit"]),
                ])
            replayed = entry["kimi300"]
            metrics = replayed["metrics"]
            replay.append([
                name, badge, _calls(replayed["routing"]), fraction(metrics["correct"], metrics["rows"]),
                number(metrics["macro_f1"], 4), percent(metrics["legit_fpr"]), replayed["fixed"],
                replayed["introduced"], replayed["fallback"], _count(replayed["total_tokens"]),
            ])
            if int(budget) == reference:
                for label, counts in entry["validation"]["false_legit_by_class"].items():
                    errors.append([
                        name, CLASS_NAMES.get(label, label), counts["errors"], counts["routed"],
                        counts["errors"] - counts["routed"],
                    ])
                for alternative in entry["alternatives"]:
                    candidate = alternative["policy"]
                    stats = alternative["out_of_fold"]
                    alternatives.append([
                        name, MODE_NAMES[candidate["mode"]], SCORE_NAMES[candidate["score"]], _calls(stats),
                        fraction(stats["captured_errors"], stats["errors"]),
                        fraction(stats["captured_false_legit"], stats["false_legit"]),
                    ])
    kimi = summary["kimi_only"]
    metrics = kimi["metrics"]
    replay.append([
        "Kimi few-shot", "Все SQL", _count(summary["replay_rows"]), fraction(metrics["correct"], metrics["rows"]),
        number(metrics["macro_f1"], 4), percent(metrics["legit_fpr"]), "—", "—", "—", _count(kimi["total_tokens"]),
    ])
    budgets = " / ".join(f"{budget} %" for budget in summary["budgets"])
    return "\n\n".join([
        "# Пороги маршрутизации для пяти классов MySQL",
        "LinearSVC и MultinomialNB присваивают SQL один из пяти классов. Если прогноз — `legit`, применяем порог "
        "раннего штатного ответа. Для четырёх остальных прогнозов применяем второй порог. При оценке выше порога "
        "возвращаем ответ ML. При оценке на пороге или ниже передаём SQL в Kimi. "
        "[Настройки пяти­классовых моделей](../mysql_five_class_v3/README.md)",
        "## Подбор на обучающих фолдах",
        f"Пороги подбирали по {_count(summary['training_rows'])} прогнозам на удержанных групповых фолдах. "
        "Сравнили оценку первого класса и разрыв между первым и вторым классами. "
        "Для каждой оценки также проверили общий порог и два порога по предсказанной группе. "
        f"Ориентиры доли обращений — {budgets}. При подборе все запросы с равной оценкой в группе проходят порог вместе.",
        "В пределах каждого бюджета выбирали пороги, которые передают на проверку больше ошибок ML. "
        "При равенстве предпочитали вариант, который передаёт больше ошибочных `legit`, а затем требует меньше "
        "обращений. Для LinearSVC использовали оценки функции решения, для Байеса — оценки вероятности класса. "
        "Точные численные значения порогов сохранены в сводке.",
        table(["Модель", "Ориентир", "Оценка", "Порог при прогнозе legit", "Порог при остальных прогнозах"], thresholds),
        f"### Сравнение оценок и способов подбора при ориентире {reference} %",
        table(["Модель", "Способ", "Оценка", "Передаём", "Ошибок передано", "Ложных legit передано"], alternatives),
        "## Сколько ошибок отбирают пороги",
        f"Готовые пороги применили к {_count(summary['validation_rows'])} валидационным SQL. "
        "Доля обращений зависит от распределения оценок на новых данных. "
        "В столбцах с долями ошибок знаменатель — все ошибки соответствующего вида. "
        "Ранний `legit` означает, что ML вернула штатный класс без обращения к Kimi. "
        "Каждый бюджет настраивали отдельно, поэтому при переходе к другому бюджету набор запросов может измениться.",
        table(["Модель", "Ориентир", "Раздел", "Передаём", "Ошибок передано", "Ложных legit передано",
               "Ранних legit", "Ошибочных ранних legit"], workpoints),
        f"### Ложные legit по классам на валидации при ориентире {reference} %",
        table(["Модель", "Эталонный класс", "Всего ложных legit", "Выбрано для Kimi", "Ранние ложные legit"], errors),
        "## Проверка с сохранёнными ответами Kimi",
        f"На общих {summary['replay_rows']} SQL валидации воспроизвели каскад с ранее сохранёнными ответами Kimi "
        "few-shot. При отсутствии метки Kimi сохраняли прогноз ML. Токены в таблице относятся к ранее выполненным "
        "вызовам по тем запросам, которые отобрал порог. [Архив проверки Kimi](../mysql_llm_v3_kimi300/README.md)",
        table(["Модель", "Ориентир", "Обращений к Kimi", "Верно", "Macro-F1", "FPR на legit", "Исправлено",
               "Добавлено ошибок", "Ответов ML сохранено при сбое", "Токенов"], replay),
        "Для воспроизведения запустите `python src/evaluate_mysql_routing.py` из корня проекта.",
        "[Точные пороги, метрики и происхождение данных](summary.json) · [Решения по запросам](decisions_300.jsonl)",
    ]) + "\n"
