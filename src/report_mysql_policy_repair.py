"""Plot the paired change in validation metrics on the same 1,200 observations."""
from hashlib import sha256
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter


OUT = Path(__file__).resolve().parents[1] / "results/mysql_policy_repair"
MODELS = {"LogisticRegression":"Logistic Regression", "LinearSVC":"LinearSVC", "RandomForest":"Random Forest"}


def render(directory=OUT):
    report = json.loads((directory / "development.json").read_bytes())
    if report["predictions"] != sha256((directory / "validation_predictions.csv.gz").read_bytes()).hexdigest():
        raise ValueError("Validation report and saved predictions differ")
    models = report["models"]
    if set(models) != set(MODELS) or any(m["validation"]["rows"] != 1200 or m["baseline"]["rows"] != 1200
                                         for m in models.values()):
        raise ValueError("Expected three models and one shared validation partition")
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.7), sharey=True)
    fig.subplots_adjust(left=.18, right=.95, top=.68, bottom=.16, wspace=.23)
    fig.text(.04, .92, "Что изменило новое представление прав", fontsize=18, weight="bold")
    fig.text(.04, .84, "Валидация на одних и тех же 1 200 запросах MySQL", color="#435361", fontsize=11)
    colors = ("#797D85", "#006B6A")
    for ax, title, get_value in zip(axes, ("Macro-F1 по пяти классам", "Ложные тревоги на 600 штатных"),
                                     (lambda m:m["macro_f1"], lambda m:m["gate"]["fpr"]), strict=True):
        ax.set_title(title, fontsize=11, loc="left")
        for i, method in enumerate(MODELS):
            values = [get_value(models[method][stage]) for stage in ("baseline","validation")]
            ax.hlines(i, min(values), max(values), color="#B5C3C9", lw=2.2)
            for j, value in enumerate(values):
                ax.scatter(value, i, s=68, color=colors[j], zorder=3)
                label = (f"{value:.3f}" if ax is axes[0] else f"{100 * value:.1f} %").replace(".", ",")
                ax.annotate(label, (value, i), xytext=(0, 10 if j else -16), textcoords="offset points",
                            ha="center", color=colors[j], fontsize=9)
        ax.set(xlim=(-.05, 1.05), ylim=(2.6,-.6), yticks=range(3), yticklabels=list(MODELS.values()),
               xticks=[0,.25,.5,.75,1])
        if ax is axes[1]:
            ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.grid(axis="x", color="#E4EAED")
        ax.set_axisbelow(True)
        ax.tick_params(length=0, pad=6)
        for spine in ax.spines.values():
            spine.set_visible(False)
    legend = [Line2D([], [], marker="o", linestyle="", color=c) for c in colors]
    fig.legend(legend, ["Исходная модель", "После исправления"], loc="lower center",
               bbox_to_anchor=(.50, .00), frameon=False, ncol=2)
    destination = directory / "validation_comparison.png"
    fig.savefig(destination, dpi=165, facecolor="white")
    plt.close(fig)
    return destination


if __name__ == "__main__":
    print(render())
