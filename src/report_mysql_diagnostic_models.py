"""Export classwise and model-level tables and a comparison figure for the four-class diagnostic."""
import csv
import io
import json
from pathlib import Path

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Patch

from mysql_diagnostic_scores import LABELS, MEASURED
from mysql_superviz_registry import install_snapshot


OUT = Path(__file__).resolve().parents[1] / "results/mysql_diagnostic_ml_v1"
METHODS = {"LogisticRegression":"Logistic Regression", "LinearSVC":"LinearSVC", "RandomForest":"Random Forest"}
NAMES = {"legit":"Штатный запрос", "privilege":"Повышение привилегий",
         "exfiltration":"Эксфильтрация", "obfuscated":"Обфускация"}
COLORS = ("#226788", "#A74B1D", "#66508C")
HATCHES = ("", "//", "..")


def _csv(rows):
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue().encode("utf-8-sig")


def _plot_value(ax, y, value, method_index, height):
    color = COLORS[method_index]
    if value is None:
        ax.text(1, y, "н/д", va="center", color="#505050", fontsize=9)
        return
    percent = 100 * value
    ax.barh(y, percent, height=height, color=color, edgecolor="#172738", linewidth=0.45,
            hatch=HATCHES[method_index], zorder=2)
    if value == 0:
        ax.plot(0, y, "|", color=color, markersize=8, markeredgewidth=2, clip_on=False, zorder=3)
    value_label = f"{percent:.1f}".replace(".", ",") + " %"
    ax.text(percent + 1.4, y, value_label, va="center", color="#172738", fontsize=9)


def _figure(models, support):
    figure = Figure(figsize=(13.2, 6), dpi=140, facecolor="white")
    FigureCanvasAgg(figure)
    left = figure.add_axes((0.18, 0.13, 0.38, 0.61))
    right = figure.add_axes((0.715, 0.31, 0.245, 0.33))
    figure.text(0.025, 0.94, "Закрытая диагностика MySQL", size=22, weight="bold", color="#172738")
    figure.text(0.025, 0.88, f"Четыре класса  •  {sum(support.values()):,} событий".replace(",", " "),
                size=13, color="#435361")
    left.set_title("Полнота по строгой метке (recall)", loc="left", fontsize=13, pad=13)
    right.set_title("Ложные тревоги (FPR)", loc="left", fontsize=13, pad=13)
    positions = [0.85 * i for i in range(len(MEASURED))]
    for ci, label in enumerate(MEASURED):
        for mi, method in enumerate(METHODS):
            _plot_value(left, positions[ci] + (mi - 1) * 0.20, models[method]["by_class"][label]["recall"], mi, 0.16)
    for mi, method in enumerate(METHODS):
        _plot_value(right, mi, models[method]["fpr"], mi, 0.44)
    left.set_yticks(positions, [f"{NAMES[k]}\nn = {support[k]}" for k in MEASURED], fontsize=10)
    right.set_yticks(range(3), METHODS.values(), fontsize=10)
    for ax in (left, right):
        ax.set_xlim(0, 120)
        ax.set_xticks([0, 25, 50, 75, 100], ["0", "25", "50", "75", "100 %"])
        ax.tick_params(axis="both", which="both", length=0, pad=5, labelcolor="#253443")
        ax.grid(axis="x", color="#DCE2E5", zorder=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
    left.set_ylim(positions[-1] + 0.4, -0.4)
    right.set_ylim(2.6, -0.6)
    legend = [Patch(facecolor=COLORS[i], hatch=HATCHES[i], edgecolor="#172738", linewidth=.45, label=name)
              for i, name in enumerate(METHODS.values())]
    figure.legend(handles=legend, loc="lower left", bbox_to_anchor=(0.175, 0.015), ncol=3, frameon=False, fontsize=11)
    figure.text(0.715, 0.17, "Доля штатных запросов,\nклассифицированных как атака.", size=10, color="#435361")
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png", dpi=150, metadata={"Software":"NIRS"})
    return buffer.getvalue()


def render(report, output_dir):
    """Create summary.csv, per_class.csv and diagnostic_recall.png from aggregate scores."""
    data = report["models"]
    if set(data) != set(METHODS):
        raise ValueError("Expected the three preregistered models")
    models = {method:data[method]["overall"] for method in METHODS}
    support = {k:models["LinearSVC"]["by_class"][k]["support"] for k in LABELS}
    if (support["sqli"] or any(support[k] <= 0 for k in MEASURED)
            or any({k:r["by_class"][k]["support"] for k in LABELS} != support or sum(support.values()) != r["rows"]
                   for r in models.values())):
        raise ValueError("Expected identical diagnostic samples of four represented classes")
    summaries, classes = [], []
    for method, result in models.items():
        summaries.append(dict(model=method, rows=result["rows"], macro_f1_4=result["macro_f1"],
                              strict_accuracy=result["strict_accuracy"], supported_accuracy=result["supported_accuracy"],
                              binary_attack_recall=result["binary_attack_recall"], legitimate_rows=result["legitimate_rows"],
                              false_alarms=result["false_alarms"], fpr=result["fpr"],
                              predicted_sqli=result["by_class"]["sqli"]["predicted_support"]))
        for label in LABELS:
            classes.append(dict(model=method, reference_class=label, **result["by_class"][label]))
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    outputs = {"summary.csv":_csv(summaries), "per_class.csv":_csv(classes),
               "diagnostic_recall.png":_figure(models, support)}
    for name, content in outputs.items():
        install_snapshot(destination / name, content)
    return {name: destination / name for name in outputs}


if __name__ == "__main__":
    render(json.loads((OUT / "evaluation.json").read_bytes()), OUT)
