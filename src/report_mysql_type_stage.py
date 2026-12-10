"""Render the MySQL classification report for the two local ML stages."""

from report_mysql_ml_v3 import fraction, number, percent, table


MODEL_NAMES = {"linear_svc": "LinearSVC", "multinomial_nb": "MultinomialNB"}
VIEW_NAMES = {"tfidf": "TF-IDF", "structure_tfidf": "Структура + TF-IDF"}
SPLIT_NAMES = {"out_of_fold": "Удержанные фолды", "validation": "Валидация"}
CLASS_NAMES = {
    "legit": "Штатные",
    "sqli": "SQL-инъекции",
    "privilege": "Повышение привилегий",
    "exfiltration": "Эксфильтрация",
    "obfuscated": "Обфускация",
}


def _settings(config):
    return ", ".join(f"`{key}={value:g}`" for key, value in config["params"].items())


def render(summary):
    training_rows = f"{summary['training_rows']:,}".replace(",", "\u202f")
    types_rows = f"{summary['training_types_rows']:,}".replace(",", "\u202f")
    validation_rows = f"{summary['validation_rows']:,}".replace(",", "\u202f")
    candidates = sum(len(configs) for configs in summary["tuning"].values())
    configurations = []
    comparison = []
    errors = []
    by_class = []
    by_stage = []
    for model_key, model in summary["models"].items():
        name = MODEL_NAMES[model_key]
        for key, caption in (("binary_configuration", "Бинарный слой"),
                             ("type_configuration", "Четыре типа"),
                             ("flat_configuration", "Пять классов")):
            config = model[key]
            configurations.append([name, caption, VIEW_NAMES[config["view"]], _settings(config),
                                   number(config["mean_macro_f1"], 4)])

        for split, split_name in SPLIT_NAMES.items():
            result = model[split]
            flat, chain = result["flat"], result["hierarchy"]
            conditional = result["conditional_types"]
            comparison.append([
                split_name, name, fraction(flat["correct"], flat["rows"]), number(flat["macro_f1"], 4),
                fraction(chain["correct"], chain["rows"]), number(chain["macro_f1"], 4),
                number(chain["macro_f1"] - flat["macro_f1"], 4), percent(flat["legit_fpr"]),
                percent(chain["legit_fpr"]),
            ])
            entry = result["errors"]
            errors.append([
                split_name, name, fraction(conditional["correct"], conditional["rows"]),
                number(conditional["macro_f1"], 4), entry["binary_missed_non_legit"],
                entry["binary_false_alarm"], entry["wrong_type_after_gate"],
            ])
            if split == "validation":
                for label in flat["classes"]:
                    flat_class, chain_class = flat["per_class"][label], chain["per_class"][label]
                    by_class.append([name, CLASS_NAMES[label], flat_class["support"],
                                     percent(flat_class["recall"]), percent(chain_class["recall"])])
                for label in conditional["classes"]:
                    breakdown = entry["by_type"][label]
                    by_stage.append([name, CLASS_NAMES[label], breakdown["support"], breakdown["binary_miss"],
                                     breakdown["wrong_type"], breakdown["correct"]])

    return "\n\n".join([
        "# Классификатор четырёх типов и проверка двух ML-ступеней",
        f"Выпуск `{summary['release']}`. Бинарная модель возвращает `legit` или `non_legit`. "
        "При `legit` обработка заканчивается. При `non_legit` классификатор типов выбирает `sqli`, "
        "`privilege`, `exfiltration` или `obfuscated`. Прямая классификация пяти классов служит контролем "
        "для оценки этой схемы. [Результаты бинарного слоя](../mysql_binary_v3/README.md)",
        "## Обучение и выбор настроек",
        f"На {training_rows} обучающих SQL использовали те же три групповых фолда, что и на бинарном "
        f"этапе. Проверили {candidates} настройки моделей пяти и четырёх классов. TF-IDF и структурные "
        f"преобразования обучались внутри каждого фолда. Классификатор четырёх типов обучали на {types_rows} "
        "запросах этих типов. В обучении прямого классификатора участвовали все пять классов. "
        "Настройки выбирали по среднему macro-F1 на удержанных фолдах.",
        table(["Модель", "Задача", "Представление", "Настройка", "Средний macro-F1 на фолдах"], configurations),
        "## Пять классов напрямую и через бинарный слой",
        f"Обе схемы проверили на одних и тех же {validation_rows} валидационных SQL. "
        "При расчёте метрик двухступенчатой схемы решение о передаче "
        "на второй слой принимает бинарная модель. Ложная тревога означает, что эталонный `legit` получил "
        "один из четырёх остальных классов.",
        table(["Раздел", "Модель", "Напрямую, верно", "Напрямую, macro-F1", "Две ступени, верно",
               "Две ступени, macro-F1", "Разница macro-F1", "FPR напрямую", "FPR двух ступеней"], comparison),
        "## Ошибки по ступеням",
        "При отдельной проверке четырёх типов классификатор получает все запросы с эталонным нештатным классом. "
        "Эта оценка показывает результат второй ступени при безошибочном отборе. В сквозной проверке среди её "
        "ошибок считаем только неверные типы у нештатных запросов, которые первый слой передал дальше.",
        table(["Раздел", "Модель", "Четыре типа, верно", "Четыре типа, macro-F1", "Нештатные приняты за legit",
               "Штатные переданы дальше", "Тип выбран неверно"], errors),
        "В обучении и валидации у каждого из четырёх типов свой источник. Все SQLi из Superviz26, "
        "а три остальных типа из отдельных авторских наборов. Модель получает только признаки SQL. "
        "Связь источника с классом оставляет возможность распознавать характерные формы корпуса. "
        "Проверка переноса на отложенных запросах покажет, насколько сохраняется качество.",
        "### Полнота по классам на валидации",
        table(["Модель", "Класс", "Всего SQL", "Напрямую", "Две ступени"], by_class),
        "### Где потерялись нештатные запросы на валидации",
        table(["Модель", "Эталонный тип", "Всего SQL", "Первый слой вернул legit", "Второй слой выбрал другой тип",
               "Итоговый тип верен"], by_stage),
        "Для порогового эксперимента сохранены оценки бинарного слоя, два лучших класса второй ступени и разрыв "
        "между ними. Оценки LinearSVC берутся из `decision_function`, у Байеса используются модельные вероятности. "
        "Прогноз типа сохранён для каждой строки, чтобы сравнить разные варианты отбора. "
        "Для воспроизведения запустите `python src/train_mysql_type_stage.py` из корня проекта. "
        "[Метрики, матрицы и контрольные суммы артефактов](summary.json) · [Прогнозы по запросам](predictions.csv.gz)",
    ]) + "\n"
