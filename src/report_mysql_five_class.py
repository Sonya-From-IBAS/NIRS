"""Render the tuning and evaluation report for direct five-class MySQL detection."""

from report_mysql_ml_v3 import fraction, number, percent, table
from report_mysql_type_stage import CLASS_NAMES, MODEL_NAMES, VIEW_NAMES


def _settings(params):
    settings = []
    for key, value in params.items():
        if isinstance(value, bool):
            display = "да" if value else "нет"
        elif isinstance(value, (float, int)):
            display = f"{value:g}".replace(".", ",")
        else:
            display = "по умолчанию" if value is None else str(value)
        settings.append(f"`{key}={display}`")
    return ", ".join(settings)


def _metrics_row(model, caption, metrics):
    return [
        model, caption, fraction(metrics["correct"], metrics["rows"]), percent(metrics["accuracy"]),
        number(metrics["macro_f1"], 4), percent(metrics["legit_fpr"]),
    ]


def render(summary):
    """Render a report from frozen tuning choices and metrics on the two partitions."""
    training_rows = f"{summary['training_rows']:,}".replace(",", "\u202f")
    validation_rows = f"{summary['validation_rows']:,}".replace(",", "\u202f")
    grid = summary["grid"]
    views = ", ".join(VIEW_NAMES.get(view, view) for view in grid["views"])
    values = " / ".join(f"{value:g}".replace(".", ",") for value in grid["values"])
    extra_alpha = " / ".join(f"{value:g}".replace(".", ",") for value in grid["multinomial_nb_extra_alpha"])
    configurations = []
    metrics = []
    recall = []
    for key, model in summary["models"].items():
        name = MODEL_NAMES.get(key, key)
        config = model["configuration"]
        configurations.append([
            name, VIEW_NAMES.get(config["view"], config["view"]), _settings(config["params"]),
            number(config["mean_macro_f1"], 4),
        ])
        for split, caption in (("out_of_fold", "Удержанные фолды"), ("validation", "Валидация"),
                              ("prior_validation", "Валидация, прежняя настройка")):
            metrics.append(_metrics_row(name, caption, model[split]))
        for label, stats in model["validation"]["per_class"].items():
            earlier = model["prior_validation"]["per_class"][label]
            recall.append([
                name, CLASS_NAMES.get(label, label), fraction(earlier["correct"], earlier["support"]),
                fraction(stats["correct"], stats["support"]), percent(stats["recall"]),
            ])

    return "\n\n".join([
        "# Подбор параметров для пяти классов MySQL",
        f"В выпуске `{summary['release']}` каждый запрос получает один из пяти классов. "
        "Текущий ML-слой сразу различает `legit`, `sqli`, `privilege`, `exfiltration` и `obfuscated`.",
        "## Подбор на обучающих фолдах",
        f"На {training_rows} SQL и трёх зафиксированных групповых фолдах проверили {len(summary['tuning'])} настроек. "
        f"Представления SQL — {views}. Значения `C` для LinearSVC и `alpha` для Байеса — {values}. "
        "У LinearSVC сравнили стандартные веса со сбалансированными. Последние пересчитывались по частотам "
        "классов обучающей части каждого фолда. У Байеса сравнили равные априорные вероятности с частотами классов.",
        f"В исходной сетке лучшее сглаживание Байеса пришлось на верхнюю границу. Для TF-IDF с равными "
        f"априорными вероятностями дополнительно проверили `alpha` {extra_alpha} на тех же фолдах.",
        "Преобразования признаков обучались на обучающих частях фолдов. Настройки выбирали по среднему "
        f"macro-F1 на удержанных частях. После подбора модели переобучили на всех {training_rows} SQL.",
        table(["Модель", "Признаки", "Настройки", "Средний macro-F1 на фолдах"], configurations),
        "## Сравнение качества",
        f"Валидация проведена на одних и тех же {validation_rows} запросах. "
        "FPR показывает долю штатных запросов, получивших один из четырёх остальных классов. "
        "[Прежнее прямое сравнение](../mysql_type_v3/README.md)",
        table(["Модель", "Раздел", "Верно", "Accuracy", "Macro-F1", "FPR на legit"], metrics),
        "## Полнота по классам на валидации",
        table(["Модель", "Класс", "Прежде верно", "Сейчас верно", "Полнота"], recall),
        "Для четырёх нештатных типов источник связан с классом. Это может облегчать распознавание форм из корпуса. "
        "Отдельный контроль переноса предусмотрен после фиксации правил маршрутизации. "
        "[Состав разделов и протокол проверки](../../MYSQL_DETECTOR_PLAN.md#51-данные-и-протокол-проверки)",
        "## Данные для подбора порога",
        "По каждому SQL сохранены оценки всех классов `score_<class>`, оценка победителя `best_score`, "
        "второй класс `second_class` и отрыв первого класса от второго `top2_gap`. "
        "Оценки LinearSVC получены из `decision_function`. Байес возвращает некалиброванные вероятности классов. "
        "Связь этих оценок с частотой ошибок проверим на следующем шаге.",
        "Из корня проекта запустите `python src/train_mysql_five_class.py fit` для воспроизведения подбора. "
        "Команда `python src/train_mysql_five_class.py predict query.sql --model linear_svc` "
        "классифицирует один запрос и возвращает оценки. Для Байеса укажите `--model multinomial_nb`.",
        "[Все настройки, метрики и матрицы ошибок](summary.json) · [Прогнозы по запросам](predictions.csv.gz)",
    ]) + "\n"
