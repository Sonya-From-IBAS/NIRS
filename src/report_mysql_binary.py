"""Summarize out-of-fold predictions for the binary MySQL classifier."""

from bisect import bisect_right
from collections import Counter
from io import BytesIO
from itertools import groupby
from math import isfinite
from operator import itemgetter

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

from mysql_ml_evaluation import CLASSES
from report_mysql_ml_v3 import number, percent, table


BINARY_CLASSES = ("legit", "non_legit")
NON_LEGIT = CLASSES[1:]
COVERAGE_POINTS = (10, 25, 40, 50)
MODEL_NAMES = {"linear_svc": "LinearSVC", "multinomial_nb": "MultinomialNB"}
CLASS_NAMES = {
    "sqli": "SQL-инъекция",
    "privilege": "Повышение привилегий",
    "exfiltration": "Эксфильтрация",
    "obfuscated": "Обфускация",
}


def _early_legit(rows, support):
    """Include every equal-score group as a whole when simulating a threshold."""
    ranked = sorted(((float(row["legit_score"]), row["target_class"]) for row in rows), reverse=True)
    if not all(isfinite(score) for score, _ in ranked):
        raise ValueError("Non-finite legit scores cannot be ranked")
    accepted = [0]
    thresholds = [None]
    missed = {label: [0] for label in NON_LEGIT}
    cumulative = Counter()
    for score, group in groupby(ranked, key=itemgetter(0)):
        cumulative.update(label for _, label in group)
        accepted.append(cumulative.total())
        thresholds.append(score)
        for label in NON_LEGIT:
            missed[label].append(cumulative[label])

    operating_points = {}
    for percent in COVERAGE_POINTS:
        # A score threshold cannot split ties to attain an exact row budget.
        index = bisect_right(accepted, len(rows) * percent // 100) - 1
        missed_counts = {label: missed[label][index] for label in NON_LEGIT}
        operating_points[str(percent)] = {
            "threshold": thresholds[index],
            "accepted": accepted[index],
            "accepted_fraction": accepted[index] / len(rows),
            "missed_non_legit": sum(missed_counts.values()),
            "missed_by_class": {
                label: {"missed": amount, "support": support[label],
                        "miss_rate": amount / support[label] if support[label] else None}
                for label, amount in missed_counts.items()
            },
        }
    return {
        "operator": ">=",
        "operating_points": operating_points,
        "curve": {"accepted": accepted, "thresholds": thresholds, "missed_by_class": missed},
    }


def summarize_binary(rows):
    """Score each binary decision and sweep a separate early-legit gate by decreasing score."""
    rows = list(rows)
    classes = [row["target_class"] for row in rows]
    predicted = [row["model_label"] for row in rows]
    if not rows or set(classes) - set(CLASSES) or set(predicted) - set(BINARY_CLASSES):
        raise ValueError("Expected five-class targets and valid binary labels")
    support = Counter(classes)
    if support["legit"] in (0, len(rows)):
        raise ValueError("Both reference outcomes are needed for binary evaluation")
    truth = ["legit" if label == "legit" else "non_legit" for label in classes]
    counts = Counter(zip(truth, predicted, strict=True))
    stage_errors = Counter(label for label, answer in zip(classes, predicted, strict=True) if answer == "legit")
    false_alarms = counts["legit", "non_legit"]
    return {
        "rows": len(rows),
        "correct": sum(counts[label, label] for label in BINARY_CLASSES),
        "accuracy": float(accuracy_score(truth, predicted)),
        "macro_f1": float(f1_score(truth, predicted, labels=BINARY_CLASSES, average="macro")),
        "balanced_accuracy": float(balanced_accuracy_score(truth, predicted)),
        "fpr_legit": false_alarms / support["legit"],
        "false_alarms_on_legit": false_alarms,
        "non_legit_recall": counts["non_legit", "non_legit"] / (len(rows) - support["legit"]),
        "label_order": list(BINARY_CLASSES),
        "confusion_matrix": [[counts[actual, answer] for answer in BINARY_CLASSES] for actual in BINARY_CLASSES],
        "misses_by_class": {
            label: {"missed": stage_errors[label], "support": support[label],
                    "miss_rate": stage_errors[label] / support[label] if support[label] else None}
            for label in NON_LEGIT
        },
        "early_legit": _early_legit(rows, support),
    }


def plot_early_legit(summary_by_model):
    """Return one PNG comparing class-specific error rates under early acceptance."""
    figure = Figure(figsize=(5.4 * len(summary_by_model), 4.7), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots(1, len(summary_by_model), sharex=True, sharey=True, squeeze=False)
    # Plot each actual threshold boundary, keeping jumps for tied rows.
    for axis, (model, summary) in zip(axes.flat, summary_by_model.items(), strict=True):
        curve = summary["early_legit"]["curve"]
        end = bisect_right(curve["accepted"], summary["rows"] * 60 // 100)
        x = [count / summary["rows"] for count in curve["accepted"][:end]]
        for label, missed in curve["missed_by_class"].items():
            total = summary["misses_by_class"][label]["support"]
            if total:
                axis.step(x, [count / total for count in missed[:end]], where="post", label=CLASS_NAMES[label])
        axis.set(xlim=(0, 0.6), title=MODEL_NAMES.get(model, model),
                 xlabel="Доля всех SQL с ранним ответом legit")
        axis.xaxis.set_major_formatter(PercentFormatter(1))
        axis.yaxis.set_major_formatter(PercentFormatter(1))
        axis.grid(alpha=0.25)
    axes.flat[0].set_ylim(bottom=0)
    figure.supylabel("Доля пропусков внутри исходного класса")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncols=2, frameon=False)
    output = BytesIO()
    figure.savefig(output, format="png", dpi=155)
    return output.getvalue()


def render_binary(summary_by_model, *, plot_name="early_legit.png"):
    """Render binary metrics and sample routing budgets from OOF results."""
    metrics, per_class, sweep = [], [], []
    for model, result in summary_by_model.items():
        name = MODEL_NAMES.get(model, model)
        metrics.append([name, f"{result['correct']}/{result['rows']}", percent(result["accuracy"]),
                        number(result["macro_f1"], 4), percent(result["balanced_accuracy"]),
                        percent(result["non_legit_recall"]), percent(result["fpr_legit"])])
        for label, entry in result["misses_by_class"].items():
            per_class.append([name, CLASS_NAMES[label], f"{entry['missed']}/{entry['support']}",
                              percent(entry["miss_rate"])])
        for budget, point in result["early_legit"]["operating_points"].items():
            misses = point["missed_by_class"]
            sweep.append([name, f"{budget} %", f"{point['accepted']}/{result['rows']}",
                          percent(point["accepted_fraction"]), point["missed_non_legit"],
                          *(f"{misses[label]['missed']}/{misses[label]['support']}" for label in NON_LEGIT)])
    return "\n\n".join([
        "## Прогнозы на удержанных фолдах",
        "Каждый SQL получил прогноз от модели, обученной на двух других групповых фолдах.",
        table(["Модель", "Верно", "Accuracy", "Macro-F1", "Balanced accuracy", "Recall non_legit", "FPR на legit"],
              metrics),
        "## Пропуски по исходным классам",
        table(["Модель", "Исходный класс", "Принято за legit", "Доля пропусков"], per_class),
        "## Раннее принятие штатных запросов",
        "Для LinearSVC берём оценку в направлении класса `legit`, а для Байеса — оценку вероятности этого класса. "
        "Опускаем порог от самой высокой оценки и смотрим, сколько SQL получат ранний ответ "
        "`legit`. Запросы с одинаковой оценкой проходят порог вместе. Для каждого ориентира приведена "
        "наибольшая достижимая доля в пределах заданного ограничения.",
        f"![Доля пропусков каждого класса при ранней выдаче legit]({plot_name})",
        table(["Модель", "Ориентир", "Ранних legit", "Доля всех SQL", "Всего пропусков",
               "SQLi", "Привилегии", "Эксфильтрация", "Обфускация"], sweep),
        "Доли пропусков по классам рассчитаны от всех запросов соответствующего исходного класса.",
    ]) + "\n"
