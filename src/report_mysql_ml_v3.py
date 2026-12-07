"""Render the five-class ML study from saved tuning, evaluation and model manifests."""
import argparse
import json
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter


NAMES = {"logistic": "Logistic Regression", "linear_svc": "LinearSVC", "random_forest": "Random Forest"}
VIEWS = {"structure": "Структура", "structure_tfidf": "Структура + TF-IDF"}
PARTS = {"validation": "Валидация", "diagnostic": "Открытая диагностика"}


def number(value, digits=3):
    return "—" if value is None else f"{value:.{digits}f}".replace(".", ",")


def percent(value):
    return "—" if value is None else number(100 * value, 2) + " %"


def fraction(numerator, denominator):
    return f"{numerator}/{denominator}"


def table(headers, rows):
    return "\n".join("| " + " | ".join(map(str, row)) + " |"
                     for row in [headers, ["---"] * len(headers), *rows])


def parameters(values):
    weights = "сбалансированные" if values["class_weight"] == "balanced" else "равные"
    if "C" in values:
        return f"C = {values['C']:g}, веса {weights}".replace(".", ",")
    depth = values["max_depth"] if values["max_depth"] is not None else "без ограничения"
    return f"глубина {depth}, минимум в листе {values['min_samples_leaf']}, веса {weights}"


def plot_confusions(models, path):
    fig = Figure(figsize=(15, 5.3), layout="constrained")
    FigureCanvasAgg(fig)
    axes = fig.subplots(1, 3)
    for ax, (model, title) in zip(axes, NAMES.items(), strict=True):
        metrics = models[model]["overall"]
        counts = np.asarray(metrics["confusion_matrix"])
        totals = counts.sum(axis=1, keepdims=True)
        ratio = np.divide(counts, totals, out=np.zeros_like(counts, dtype=float), where=totals != 0)
        im = ax.imshow(ratio, vmin=0, vmax=1, cmap="Blues", interpolation="nearest")
        for (i, j), n in np.ndenumerate(counts):
            ax.text(j, i, str(n), ha="center", va="center", color="white" if ratio[i, j] > .58 else "#172734")
        ax.set_title(title, fontsize=14)
        ax.set_xticks(range(len(counts)), labels=metrics["classes"], rotation=35, ha="right")
        ax.set_yticks(range(len(counts)), labels=metrics["classes"])
        ax.set_xlabel("Прогноз")
    axes[0].set_ylabel("Эталон")
    fig.suptitle("Матрицы ошибок на валидации. Числа в ячейках — запросы", fontsize=16)
    fig.colorbar(im, ax=axes, shrink=.73, label="Доля внутри эталонного класса", format=PercentFormatter(1))
    fig.savefig(path, dpi=180, facecolor="white", metadata={"Software": "NIRS ML study"})


def render_report(result_dir):
    folder = Path(result_dir)
    def read(name):
        return json.loads((folder / name).read_text(encoding="utf-8"))
    tuning, evaluation, manifest = (read(name) for name in ("tuning.json", "evaluation.json", "models.json"))
    splits = evaluation["splits"]
    val = splits["validation"]["models"]
    best = tuning["best_by_model"]
    for model in NAMES:
        published = manifest["models"][model]
        if (published["view"], published["params"]) != (best[model]["view"], best[model]["params"]):
            raise ValueError(f"Tuning selection differs from the published {model} pipeline")
    sections = ["# Обучение и проверка пяти классов MySQL",
                f"Выпуск `{evaluation['release']}`, целевая метка `{evaluation['target_version']}`. "
                "Подтверждённое сокрытие получает класс `obfuscated` независимо от операции."]
    values = {model: val[model]["overall"]["macro_f1"] for model in NAMES}
    first, second = sorted(values, key=values.get, reverse=True)[:2]
    sections.append(f"На валидации macro-F1 у {NAMES[first]} составил **{number(values[first], 4)}**, "
                    f"у {NAMES[second]} — **{number(values[second], 4)}**. Разница до округления — "
                    f"{number(values[first] - values[second], 6)}. Каждый из пяти классов входит "
                    "в среднее с одинаковым весом.")
    sections.append("## Подбор внутри обучения")
    folds = tuning["folds"]
    warning_count = sum(len(t["warnings"]) for t in tuning["trials"])
    sections.append(f"На {sum(folds)} обучающих строках проверено {len(tuning['trials'])} сочетаний "
                    f"настроек и представлений. Отложенные части трёх групповых фолдов содержат "
                    f"{', '.join(map(str, folds))} запросов. Связанные запросы остаются в одном фолде. "
                    "Словарь, IDF, кодирование категорий, заполнение пропусков и масштабирование "
                    "подгонялись только на обучающей части каждого фолда. "
                    f"Предупреждений sklearn в окончательных расчётах по фолдам — {warning_count}.")
    review_path = folder / "convergence_review.json"
    if review_path.is_file():
        review = read(review_path.name)
        if review["new_fingerprint"] != tuning["fingerprint"]:
            raise ValueError("Solver review and cross-validation belong to different runs")
        sections.append("В первом поиске LinearSVC достиг лимита итераций на двух фолдах для одного "
                        "варианта. До выбора моделей лимит увеличили и повторно проверили сходимость. "
                        "[Проверка решателя и происхождение результатов](convergence_review.json)")
    cv = []
    for t in tuning["best_by_view"]:
        cv.append([NAMES[t["model"]], VIEWS[t["view"]], parameters(t["params"]),
                   " / ".join(number(f["macro_f1"]) for f in t["folds"]), number(t["mean_macro_f1"]),
                   percent(t["worst_class_recall"]), "да" if t["id"] == best[t["model"]]["id"] else ""])
    sections.append(table(["Модель", "Вход", "Лучшие настройки", "F1 по фолдам", "Средний F1",
                           "Мин. recall по внефолдовым прогнозам", "Выбран для проверки"], cv))
    training_fit = folder / "training_fit.json"
    if training_fit.is_file():
        fitted = read(training_fit.name)
        if fitted["cv_fingerprint"] != tuning["fingerprint"]:
            raise ValueError("In-sample and cross-validation results belong to different runs")
        gaps = []
        for model, name in NAMES.items():
            observed = fitted["models"][model]["macro_f1"]
            validated = val[model]["overall"]["macro_f1"]
            gaps.append([name, number(observed), number(best[model]["mean_macro_f1"]), number(validated),
                         number(observed - validated)])
        sections.extend(["### Разрыв между обучением и валидацией",
                         "Первая колонка качества показывает прогнозы финальной модели на записях, "
                         "участвовавших в её обучении. Для сравнения приведены групповые фолды и отдельная валидация.",
                         table(["Модель", "Macro-F1 на обучении", "Средний F1 на фолдах",
                                "Macro-F1 на валидации", "Обучение минус валидация"], gaps)])
    sections.append("## Проверка за пределами обучающих фолдов")
    sections.append("Выбранные настройки и представление зафиксированы по обучающим фолдам. "
                    "Каждая модель затем обучена на всём разделе обучения. FPR штатных — доля "
                    "эталонных `legit`, для которых модель выбрала любой другой класс.")
    summary, detail, robustness = [], [], []
    for split, split_name in PARTS.items():
        part = splits[split]
        for model, display in [("baseline", "Всегда штатный"), *NAMES.items()]:
            m = part["baseline"] if model == "baseline" else part["models"][model]["overall"]
            fpr = fraction(m["legit_false_positives"], m["per_class"]["legit"]["support"])
            summary.append([split_name, display, number(m["macro_f1"]), percent(m["accuracy"]),
                            fraction(m["correct"], m["rows"]), f"{percent(m['legit_fpr'])} ({fpr})"])
            if model == "baseline":
                continue
            for label in m["classes"]:
                scores = m["per_class"][label]
                detail.append([split_name, display, label, number(scores["precision"]), number(scores["recall"]),
                               number(scores["f1"]), fraction(scores["correct"], scores["support"])])
            result = part["models"][model]
            pub = result["superviz26"]
            no_comment = pub["sqli_without_comments"]
            pair = pub["length_matched_comment_free"]
            novel = pub["new_to_train"]
            renamed = result["neutral_rename"]
            flips = sum(value["flips"] for value in renamed["by_rename"].values())
            unknown = result["by_target_basis"]["obfuscation_unreviewed"]
            robustness.append([split_name, display, fraction(no_comment["correct"], no_comment["rows"]),
                               fraction(pair["both_correct"], pair["pairs"]), fraction(novel["correct"], novel["rows"]),
                               fraction(flips, renamed["tested"]), fraction(unknown["called_obfuscated"], unknown["rows"])])
    sections.append(table(["Раздел", "Метод", "Macro-F1", "Accuracy", "Верно / всего", "FPR штатных"], summary))
    for model, score in values.items():
        if score != max(values.values()):
            continue
        metric = val[model]["overall"]
        rows = metric["per_class"]
        weakest = min(rows.values(), key=lambda row: row["recall"])["recall"]
        low_recall = ", ".join(f"{label} ({fraction(row['correct'], row['support'])})"
                               for label, row in rows.items() if row["recall"] == weakest)
        errors = [(n, truth, pred) for truth, line in zip(metric["classes"], metric["confusion_matrix"])
                  for pred, n in zip(metric["classes"], line) if truth != pred and n]
        top = sorted(errors, reverse=True)[:2]
        explanation = ", ".join(f"{truth} → {pred} ({n})" for n, truth, pred in top)
        sections.append(f"У {NAMES[model]} на валидации минимальная полнота по классу {low_recall}. "
                        + (f"Чаще всего встречались ошибки {explanation}."
                           if top else "Все прогнозы совпали с эталонной меткой."))
    sections.append("![Матрицы ошибок по моделям](validation_confusion.png)")
    sections.append("### Качество по классам")
    sections.append(table(["Раздел", "Модель", "Класс", "Precision", "Recall", "F1",
                           "Верно / число эталонных"], detail))
    sections.append("## Проверка переноса между формами SQL")
    sections.append("Первые три среза относятся к Superviz26. В паре одной операции сравниваются штатный "
                    "SQL и SQLi без комментариев с близкой длиной. Формы определены после маскирования имён "
                    "и значений. Изменения ответа проверялись при нейтральном переименовании одной таблицы "
                    "или псевдонима в подходящих запросах SELECT.")
    sections.append(table(["Раздел", "Модель", "SQLi без комментария, верно", "Оба ответа верны, пар",
                           "Новая форма, верно", "Смена ответа / переименовано",
                           "Ответ obfuscated / непроверенная обфускация"], robustness))
    sections.append("### Зависимость от размера и оформления")
    sections.append("Контрольные модели переобучены на тех же данных с выбранными настройками. "
                    "Убраны 11 явных счётчиков токенов, кавычек, разделителей и комментариев, "
                    "в текстовом представлении убраны маркеры комментариев. Исполняемое содержимое "
                    "и структурные признаки, способные косвенно отражать длину, сохранены.")
    ablation = []
    for model, name in NAMES.items():
        m = evaluation["validation_ablation"][model]
        full = values[model]
        ablation.append([name, number(full), number(m["macro_f1"]), number(m["macro_f1"] - full),
                         percent(m["per_class"]["sqli"]["recall"])])
    sections.append(table(["Модель", "Исходный macro-F1", "После исключения", "Изменение",
                           "Recall SQLi после исключения"], ablation))
    sections.append("### Границы выводов")
    sections.append("В Superviz26 метки двух приложений связаны с длиной и оформлением SQL. "
                    "У части записей обфускация отдельно не проверялась, и для них используется исходная "
                    "метка операции. Проверенные положительные примеры обфускации в обучении основаны "
                    "на штатных операциях. Открытая диагностика служит для анализа ошибок. "
                    "64 отложенных запроса переноса зарезервированы для отдельной проверки. "
                    "Для оценки на новых приложениях необходима собственная выборка.")
    sections.append("[Подбор и результаты каждого фолда](tuning.json) · [Результаты оценки](evaluation.json) · "
                    "[Реестр моделей](models.json)")
    plot_confusions(val, folder / "validation_confusion.png")
    (folder / "README.md").write_text("\n\n".join(sections) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result_dir", type=Path)
    render_report(parser.parse_args().result_dir)
