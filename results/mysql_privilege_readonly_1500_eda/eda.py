"""Reproduce the read-only MySQL corpus EDA and plot, using single SQL inputs."""
import json
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import matplotlib
import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

HERE = Path(__file__).resolve().parent
SCENARIOS = HERE.parents[1] / "data" / "scenarios"
sys.path.insert(0, str(SCENARIOS))
from mysql_privilege_readonly_600_v2.verify import Command, parse, shape

SOURCE = SCENARIOS / "mysql_privilege_readonly_1500" / "pairs.json"
SPLITS = ("train", "validation", "test")
LABELS = ("legit", "privilege")


@dataclass(frozen=True)
class Row:
    split: str
    label: str
    length: int
    command: Command

    @property
    def rights(self):
        return tuple(name for name, _ in self.command.rights)

    @property
    def signatures(self):
        cmd = self.command
        levels = tuple((name, cols is not None) for name, cols in cmd.rights)
        return ((cmd.verb, self.rights), (cmd.verb, levels), shape([cmd]))

    def identifiers(self, columns):
        cmd = self.command
        names = {"schema=" + cmd.table[0]: 1, "table=" + cmd.table[1]: 1}
        names.update({f"account={user}@{host}": 1 for user, host in cmd.accounts})
        if columns:
            names.update(Counter("column=" + col for _, cols in cmd.rights for col in cols or ()))
        return names


def load_rows():
    rows = []
    pairs = json.loads(SOURCE.read_bytes())["pairs"]
    directions = Counter()
    for pair in pairs:
        commands = {}
        for record in pair["records"]:
            sql = record["sql"]
            cmd = parse(sql)
            label = record["scenario_class"]
            commands[label] = cmd
            rows.append(Row(pair["split"], label, len(sql), cmd))
        normal, positive = (commands[label] for label in LABELS)
        assert normal.table == positive.table and normal.accounts == positive.accounts
        if normal.verb != positive.verb:
            assert normal.rights == positive.rights
            directions[pair["split"]] += 1
    print("Pairs differing in direction with identical targets and rights:",
          sum(directions.values()), "/", len(pairs), dict(directions))
    return rows


def coverage(train, heldout):
    known = list(zip(*(r.signatures for r in train)))
    result = []
    for train_keys, held_keys in zip(known, zip(*(r.signatures for r in heldout))):
        familiar = set(train_keys)
        n_rows = sum(key in familiar for key in held_keys)
        n_forms = len(familiar.intersection(held_keys))
        result.append((n_rows, n_forms, len(set(held_keys))))
    return result


def diagnostics(rows):
    train, validation, test = ([r for r in rows if r.split == s] for s in SPLITS)
    print("Sizes:", len(train), len(validation), len(test))
    for sample in (train, test):
        positives = [r for r in sample if r.label == "privilege"]
        counts = Counter(name for r in positives for name in r.rights)
        print(sample[0].split, "rights mentioned among", len(positives), "violations:", dict(counts))
    lookup = {}
    for r in train:
        key = (r.command.verb, r.rights)
        assert lookup.setdefault(key, r.label) == r.label
    rules = {
        "GRANT": lambda r: r.command.verb == "GRANT",
        "write mentioned": lambda r: r.command.writes,
        "more than one right": lambda r: len(r.rights) > 1,
        "read-only policy": lambda r: r.command.positive,
    }
    for name, rule in rules.items():
        counts = [sum(rule(r) == (r.label == "privilege") for r in sample)
                  for sample in (rows, validation, test)]
        print(name, "(correct on full, validation, test)", counts)
    for sample in (validation, test):
        found = [lookup.get((r.command.verb, r.rights)) for r in sample]
        print(sample[0].split, "lookup correct / unknown:",
              sum(pred == r.label for pred, r in zip(found, sample)), found.count(None))
        print("Seen rows, seen signatures, total signatures:", coverage(train, sample))
    for columns in (False, True):
        probe = make_pipeline(DictVectorizer(), LogisticRegression(
            solver="liblinear", C=1, random_state=42, max_iter=1000))
        probe.fit([r.identifiers(columns) for r in train], [r.label for r in train])
        for sample in (validation, test):
            pred = probe.predict([r.identifiers(columns) for r in sample])
            print("Names, include columns:", columns, sample[0].split,
                  "correct:", sum(p == r.label for p, r in zip(pred, sample)))
    changed = Counter(r.rights for r in rows if r.label == "privilege"
                      and set(r.rights) - {"SELECT"} == {"INSERT"})
    print("Would change label if INSERT were allowed:", changed)
    return [100 * n / len(test) for n, _, _ in coverage(train, test)]


def draw(rows, covered):
    fig, grid = plt.subplots(2, 2, figsize=(12.5, 8.3), layout="constrained")
    verbs, counts, lengths, overlap = grid.flat
    colors = ("#146c86", "#b94c27")
    subsets = [[r for r in rows if r.label == label] for label in LABELS]
    for ax in grid.flat:
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, pad=5)
        ax.grid(axis="x" if ax in (verbs, overlap) else "y", alpha=0.19)
    for i, (label, sample, color) in enumerate(zip(LABELS, subsets, colors)):
        delta = (i - 0.5) * 0.34
        groups = [sum(r.command.verb == "GRANT" and not r.command.writes for r in sample),
                  sum(r.command.positive for r in sample),
                  sum(r.command.verb == "REVOKE" for r in sample)]
        bars = verbs.barh(np.arange(3) + delta, groups, height=0.32, color=color, label=label)
        verbs.bar_label(bars, labels=[str(n) if n else "" for n in groups], padding=3)
        pct = [100 * sum(len(r.rights) == k for r in sample) / len(sample) for k in range(1, 5)]
        counts.bar(np.arange(1, 5) + delta, pct, width=0.32, color=color)
        sql_lengths = sorted(r.length for r in sample)
        y = 100 * np.arange(1, len(sample) + 1) / len(sample)
        lengths.step(sql_lengths, y, where="post", color=color, linewidth=2)
        med = np.median(sql_lengths)
        lengths.plot(med, 50, "o", color=color)
        print(label, "operation counts:", groups, "rights counts:", Counter(len(r.rights) for r in sample),
              "length quartiles:", np.percentile(sql_lengths, [25, 50, 75]))
    verbs.set(yticks=range(3), yticklabels=["Выдача только SELECT", "Выдача прав записи", "Отзыв прав на запись"],
              xlim=(0, 1700), xlabel="Число команд")
    verbs.invert_yaxis()
    verbs.legend(frameon=False, loc="lower right")
    counts.set(xticks=range(1, 5), ylim=(0, 82), xlabel="Сколько разных прав в команде")
    counts.yaxis.set_major_formatter(PercentFormatter(100))
    lengths.set(xlabel="Длина SQL в символах", ylabel="Команды не длиннее указанного значения",
                xlim=(0, 655), ylim=(0, 102))
    lengths.yaxis.set_major_formatter(PercentFormatter(100))
    bars = overlap.barh(range(3), covered, height=0.45, color="#416383")
    overlap.bar_label(bars, labels=[f"{v:g}%" for v in covered], padding=5)
    overlap.set(yticks=range(3), yticklabels=["Глагол и виды прав", "+ уровень прав", "+ состав списков¹"],
                xlim=(0, 116), xlabel="Доля тестовых SQL со знакомой формой")
    overlap.xaxis.set_major_formatter(PercentFormatter(100))
    overlap.invert_yaxis()
    titles = ["Какие действия разделяют классы", "Доля команд с заданным числом прав",
              "Распределения длин перекрываются", "Какие формы теста встречались в обучении"]
    for ax, title in zip(grid.flat, titles):
        ax.set_title(title, loc="left", fontsize=12, fontweight="bold", pad=10)
    overlap.set_xlabel("¹ Учитываются число и пересечение столбцов,\nимена столбцов скрыты.")
    fig.suptitle("MySQL  •  1 500 нарушений режима чтения и 1 500 штатных команд",
                 fontsize=17, fontweight="bold")
    fig.savefig(HERE / "class_profiles.png", dpi=150, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    records = load_rows()
    draw(records, diagnostics(records))
