"""Plot class recall and false alarms from the frozen grouped MySQL evaluation."""
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter


OUT = Path(__file__).resolve().parents[1] / "results/mysql_grouped_ml"
CLASSES = {
    "sqli": "SQL-инъекции",
    "privilege": "Повышение привилегий",
    "exfiltration": "Эксфильтрация",
    "obfuscated": "Обфусцированные атаки",
}
MODELS = {
    "LogisticRegression": ("Logistic Regression", "#176798"),
    "LinearSVC": ("LinearSVC", "#A74C16"),
    "RandomForest": ("Random Forest", "#22755B"),
}


def render(directory=OUT):
    directory = Path(directory)
    freeze_bytes = (directory/"freeze.json").read_bytes().replace(b"\r\n", b"\n")
    frozen = json.loads(freeze_bytes)
    result = json.loads((directory/"test_results.json").read_bytes())
    if result["freeze"] != sha256(freeze_bytes).hexdigest():
        raise ValueError("Test results refer to another model freeze")
    scores = result["metrics"]
    if set(scores) != set(MODELS) or set(frozen["models"]) != set(MODELS):
        raise ValueError("Unexpected model set")
    sizes = {tuple(m["per_class"][k]["support"] for k in (*CLASSES, "legit")) for m in scores.values()}
    if len(sizes) != 1:
        raise ValueError("Test class counts differ across models")
    support = sizes.pop()
    total = sum(support)
    if min(support) < 1 or any(m["rows"] != total for m in scores.values()):
        raise ValueError("Incomplete test support")

    fig, ax = plt.subplots(figsize=(11.2, 6.8))
    fig.subplots_adjust(left=.26, right=.95, top=.77, bottom=.12)
    fig.text(.045, .95, "Распознавание типов атак и ложные тревоги", size=19, weight="bold")
    total_display = f"{total:,}".replace(",", " ")
    fig.text(.045, .892, f"Тест на новых группах операций  ·  {total_display} запросов, из них {support[-1]} штатных",
             size=11, color="#424C57")
    centers = [0, 1.18, 2.36, 3.54, 5.03]
    for offset, (model, (_, color)) in zip((-.26, 0, .26), MODELS.items()):
        m = scores[model]
        values = [m["per_class"][k]["recall"] for k in CLASSES] + [m["gate"]["fpr"]]
        if not all(isfinite(v) and 0 <= v <= 1 for v in values):
            raise ValueError("A metric lies outside the unit interval")
        for center, value in zip(centers, values):
            y = center + offset
            ax.barh(y, value, height=.205, color=color, zorder=2)
            inside = value > .915
            label = f"{100*value:.1f}".replace(".", ",") + " %"
            ax.text(value+(-.012 if inside else .01), y, label, ha="right" if inside else "left",
                    va="center", color="white" if inside else "#26313C", fontsize=9, zorder=3)

    ax.set_yticks(centers, [*CLASSES.values(), "Ложные тревоги (FPR)\nменьше — лучше"])
    ax.set_xlim(0, 1)
    ax.set_ylim(5.58, -.6)
    ax.set_xticks([0, .25, .5, .75, 1])
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    ax.axhline(4.28, color="#CCD1D6", linewidth=.9)
    ax.set_axisbelow(True)
    ax.xaxis.grid(True, color="#E1E5E8")
    ax.tick_params(axis="both", length=0, pad=8, labelsize=10)
    for spine in ax.spines.values():
        spine.set_visible(False)
    handles = [Patch(color=color, label=name) for name, color in MODELS.values()]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(.034, .858), ncol=3, frameon=False)
    fig.text(.045, .035, "Для каждого типа показана доля атак, которым модель присвоила верный основной класс.",
             color="#424C57", size=10)
    destination = directory/"comparison.png"
    fig.savefig(destination, dpi=175, facecolor="white")
    plt.close(fig)
    return destination


if __name__ == "__main__":
    print(render())
