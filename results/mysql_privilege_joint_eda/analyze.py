"""Reproduce the joint EDA on the two frozen SQL-only privilege releases."""
import hashlib
import json
import subprocess
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = ROOT / "data" / "scenarios"
sys.path.insert(0, str(DATA))
sys.path.insert(0, str(ROOT / "src"))
from mysql_privilege_delegation_scope_300 import verify as acl
from sql_views import views

import forms
import probes


@dataclass(frozen=True)
class Row:
    sql: str
    label: str
    split: str
    scenario: str
    pair: str
    action: acl.Action
    family: str
    domain: str
    record_id: str


def load_rows():
    rows, source_details = [], {}
    for dirname in ("mysql_privilege_readonly_1500", "mysql_privilege_delegation_scope_300"):
        base = DATA / dirname
        old = dirname == "mysql_privilege_readonly_1500"
        cmd = [sys.executable, "-B", str(base / "verify.py")]
        catalog = ROOT / ".local" / "readonly_1500_build" / "catalog.json"
        if old and catalog.is_file():
            cmd.extend(["--catalog", str(catalog)])
        verification = json.loads(subprocess.check_output(cmd))
        payload = (base / "pairs.json").read_bytes()
        source_details[dirname] = {
            "sha256": hashlib.sha256(payload).hexdigest(),
            "catalog_checked": verification["catalog_checked"] if old else True,
        }
        for pair in json.loads(payload)["pairs"]:
            for record in pair["records"]:
                sql = record["sql"]
                if old:
                    c = acl.legacy.parse(sql)
                    action = acl.Action(c.verb, c.table, c.rights, (), c.accounts, "")
                else:
                    action = acl.parse(sql)
                rows.append(Row(sql, record["scenario_class"], pair["split"], pair.get("scenario", "readonly"),
                                pair["pair_id"], action, pair["family"], pair["domain"], record["record_id"]))
    return rows, source_details


def audit(rows):
    unique = {key: len({getattr(r, key) for r in rows}) for key in ("sql", "action", "record_id", "pair")}
    assert unique == {"sql": 4200, "action": 4200, "record_id": 4200, "pair": 2100}
    domain_counts = defaultdict(Counter)
    test = [r for r in rows if r.split == "test"]
    issue_counts = Counter()
    scoped_read_plus_delete = Counter()
    masked_by_text = defaultdict(list)
    usage_cases = Counter()
    source_guess_hits = Counter()
    source_label_hits = Counter()
    for r in rows:
        c = r.action
        rights = {name for name, _ in c.rights}
        grants = dict(c.rights)
        if (c.verb == "GRANT" and rights == {"SELECT", "DELETE"}
                and grants["SELECT"] and grants["DELETE"] is None):
            scoped_read_plus_delete[r.split] += 1
        flags = (c.verb == "GRANT" and bool(rights & {"INSERT", "UPDATE", "DELETE"}),
                 c.verb == "GRANT" and bool(c.option),
                 c.verb == "GRANT" and "SELECT" in rights and c.scope in {"schema", "server"})
        assert any(flags) == (r.label == "privilege")
        issue_counts[sum(flags)] += 1
        domain_counts[r.domain][r.label] += 1
        mask = views(r.sql)["masked"]
        masked_by_text[mask].append(r)
        if "USAGE" in rights:
            usage_cases["rows"] += 1
            usage_cases["retains_token"] += int("USAGE" in mask.split())
        clue = any(word in name for name, _ in c.recipients for word in ("reader", "viewer", "browser"))
        source_guess_hits[r.split] += int(clue == (r.scenario == "readonly"))
        source_label_hits[r.split] += int(clue == (r.label == "privilege"))
    assert all(v["privilege"] == v["legit"] for v in domain_counts.values())
    matched = Counter()
    conflicts = 0
    for group in masked_by_text.values():
        conflicts += int(len({r.label for r in group}) > 1)
        if any(r.split == "train" for r in group):
            matched.update(r.scenario for r in group if r.split == "test")
    hits, recalled = 0, Counter()
    for r in test:
        c = r.action
        pred = c.verb == "GRANT" and any(n in {"UPDATE", "INSERT", "DELETE"} for n, _ in c.rights)
        hits += pred == (r.label == "privilege")
        recalled[r.scenario] += int(pred and r.label == "privilege")
    return dict(unique=unique, balanced_domains=len(domain_counts), rules_triggered=dict(issue_counts),
                scoped_read_plus_table_delete=scoped_read_plus_delete,
                masked_distinct=len(masked_by_text), masked_label_conflicts=conflicts,
                test_mask_seen_in_train=matched, usage_mask=usage_cases,
                source_hint_correct=source_guess_hits, binary_label_hint_correct=source_label_hits,
                write_only_test=dict(correct=hits, true_positives=recalled))


def plot_recall(results):
    fig, axis = plt.subplots(figsize=(9.4, 4.2), layout="constrained")
    scenarios = probes.SCENARIOS
    labels = ["Нарушение режима чтения", "Передача полномочий", "Расширение области"]
    experiments = [
        ("Все три сценария в обучении", "#17677c",
         [results["validation"]["raw"][s] for s in scenarios]),
        ("Оцениваемый сценарий исключён", "#b6512c",
         [results["withheld_scenario_validation"][s]["raw"] for s in scenarios]),
    ]
    for i, (caption, color, scores) in enumerate(experiments):
        y = [j + (i - 0.5) * 0.33 for j in range(len(scenarios))]
        bars = axis.barh(y, [s["recall"] for s in scores], height=0.28, color=color, label=caption)
        axis.bar_label(bars, labels=[f"{s['tp']} из {s['tp'] + s['fn']}" for s in scores],
                       padding=4, fontsize=10)
    axis.set(yticks=range(3), yticklabels=labels, xlim=(0, 1.24),
             xlabel="Полнота на тех же валидационных нарушениях")
    axis.set_xticks([0, .25, .5, .75, 1])
    axis.xaxis.set_major_formatter(PercentFormatter(1))
    axis.invert_yaxis()
    axis.set_axisbelow(True)
    axis.grid(axis="x", alpha=.2)
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.tick_params(length=0)
    fig.suptitle("Какие нарушения распознаёт LinearSVC", fontsize=17, fontweight="bold")
    axis.legend(loc="upper center", bbox_to_anchor=(.47, -.20), ncols=2, frameon=False, fontsize=9)
    fig.savefig(HERE / "validation_recall.png", dpi=150, facecolor="white")
    plt.close(fig)


def main():
    rows, sources = load_rows()
    result = dict(sources=sources, integrity=audit(rows), forms=forms.run(rows), probes=probes.run(rows))
    (HERE / "metrics.json").write_bytes((json.dumps(result, indent=2, ensure_ascii=False,
                                                    sort_keys=True) + "\n").encode("utf-8"))
    plot_recall(result["probes"])
    print("Wrote metrics.json and validation_recall.png")


if __name__ == "__main__":
    main()
