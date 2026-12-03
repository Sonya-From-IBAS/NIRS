"""Verify paired metrics from saved predictions and draw the validation comparison."""
import argparse
import csv
import gzip
import json
from collections import Counter, defaultdict
from hashlib import sha256
from math import isclose, isfinite
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MaxNLocator
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support


OUT = Path(__file__).resolve().parents[1] / "results/mysql_reference_study_v1"
METHODS = {"LogisticRegression":"Logistic Regression","LinearSVC":"LinearSVC","RandomForest":"Random Forest"}
ARMS = {"without_journal":"Без журнала","with_journal":"С журналом"}
SUPPORT = {"legit":600,"sqli":150,"privilege":150,"exfiltration":150,"obfuscated":150}


def verify(condition, message):
    if not condition:
        raise ValueError(message)


def same(a, b):
    return isclose(a, b, rel_tol=1e-12, abs_tol=1e-12)


def verify_arm(rows, result, membership=None):
    truth = [r["target"] for r in rows]
    predicted = [r["prediction"] for r in rows]
    tags = [json.loads(r["supported_tags"]) for r in rows]
    metadata = {r["id"]:(r["group"], r["target"], tuple(sorted(t))) for r,t in zip(rows,tags,strict=True)}
    verify(len(rows) == len(metadata) == 1200 and Counter(truth) == SUPPORT, "Invalid validation cohort")
    verify(membership is None or metadata == membership, "Validation membership or targets differ between arms")
    for r, valid in zip(rows,tags,strict=True):
        y, p, flagged = r["target"], r["prediction"], int(r["gate_prediction"])
        verify(isinstance(valid, list) and set(valid) <= SUPPORT.keys() and y in valid and
               (set(valid) == {y} or y == "obfuscated" and len(valid) == 2 and
                len(set(valid) & {"privilege","exfiltration"}) == 1), "Unexpected supported class set")
        verify(r["type_if_flagged"] in set(SUPPORT)-{"legit"} and flagged in (0,1) and
               p == (r["type_if_flagged"] if flagged else "legit") and isfinite(float(r["gate_score"])),
               "Inconsistent type, gate or final prediction")

    metrics, counts = result["overall"], result["counts"]
    labels = metrics["labels"]
    verify(set(labels) == set(SUPPORT) and len(labels) == len(SUPPORT), "Incomplete class vocabulary")
    cm = confusion_matrix(truth, predicted, labels=labels)
    precision, recall, f1, supports = precision_recall_fscore_support(truth,predicted,labels=labels,zero_division=0)
    valid_pred = [p in valid for p,valid in zip(predicted,tags,strict=True)]
    verify(cm.tolist() == metrics["confusion"] and metrics["rows"] == counts["rows"] == 1200
           and same(metrics["macro_f1"],float(f1.mean())) and same(metrics["accuracy"],cm.trace()/len(rows))
           and same(metrics["acceptable_accuracy"],sum(valid_pred)/len(rows))
           and counts["strict_correct"] == cm.trace() and counts["acceptable_correct"] == sum(valid_pred),
           "Inconsistent confusion counts, macro-F1 or accuracy")
    source_counts = result["slices"]["source"]
    expected_sources = {"context": {"legit":450, "exfiltration":150, "privilege":150, "obfuscated":150},
                        "superviz26": {"legit":150, "sqli":150}}
    group_prefix = {"context": "ctx/val/", "superviz26": "svop_"}
    for source, expected_support in expected_sources.items():
        counts_by_class = source_counts[source]["per_class"]
        subset = [r for r in rows if r["group"].startswith(group_prefix[source])]
        verify(source_counts[source]["rows"] == len(subset) == sum(expected_support.values())
               and Counter(r["target"] for r in subset) == expected_support
               and sum(r["target"] == r["prediction"] for r in subset) == source_counts[source]["strict_correct"]
               and {k: c["support"] for k, c in counts_by_class.items()} == expected_support,
               "Source counts differ from the study figure")
    for i, label in enumerate(labels):
        cls, totals = metrics["per_class"][label],counts["per_class"][label]
        tp, n = int(cm[i,i]),int(supports[i])
        verify(cls["support"] == totals["support"] == n and same(cls["precision"],precision[i])
               and same(cls["recall"],recall[i]) and same(cls["f1"],f1[i])
               and same(cls["fpr"],(cm[:,i].sum()-tp)/(len(rows)-n)) and totals["strict"] == tp
               and totals["acceptable"] == sum(ok and y == label for ok,y in zip(valid_pred,truth,strict=True)),
               f"Invalid class metrics: {label}")
        if label != "legit":
            class_rows = [r for r in rows if r["target"] == label]
            verified_gate = sum(int(r["gate_prediction"]) for r in class_rows) / n
            verified_type = sum(r["type_if_flagged"] == label for r in class_rows) / n
            verify(same(cls["gate_recall"], verified_gate) and same(cls["type_recall_given_true_attack"], verified_type),
                   f"Invalid stage recall: {label}")
    fp = sum(y == "legit" and p != "legit" for y,p in zip(truth,predicted,strict=True))
    tp_gate = sum(y != "legit" and p != "legit" for y,p in zip(truth,predicted,strict=True))
    gate = metrics["gate"]
    verify(gate["attack_support"] == gate["benign_support"] == counts["benign"] == 600
           and gate["missed"] == 600 - tp_gate and gate["false_alarms"] == counts["false_alarms"] == fp
           and same(gate["fpr"],fp/600) and same(counts["fpr"],fp/600)
           and same(gate["recall"],tp_gate/600) and same(gate["f1"],2*tp_gate/(600+tp_gate+fp)),
           "Invalid gate metrics")
    return metadata


def checked_results(directory):
    report = json.loads((directory / "validation.json").read_bytes())
    path = directory / "validation_predictions.csv.gz"
    verify(sha256(path.read_bytes()).hexdigest() == report["predictions"], "Prediction artifact differs from report")
    batches = defaultdict(list)
    with gzip.open(path,"rt",encoding="utf-8",newline="") as stream:
        for row in csv.DictReader(stream):
            batches[row["method"]].append(row)
    verify(set(report["models"]) == set(METHODS), "Unexpected model families")
    experiment = report["protocol"]["experiment"]
    verify(set(batches) == {f"{experiment}/{m}/{a}" for m in METHODS for a in ARMS},
           "Unexpected method/arm predictions")
    membership = None
    for m in METHODS:
        verify(set(report["models"][m]) == set(ARMS), "Incomplete journal ablation")
        for a in ARMS:
            membership = verify_arm(batches[f"{experiment}/{m}/{a}"],report["models"][m][a],membership)
        pairs = report["paired_changes"][m]
        old, new = ({row["id"]: row["prediction"] for row in batches[f"{experiment}/{m}/{a}"]} for a in ARMS)
        different = sum(old[k] != new[k] for k in membership)
        verify(pairs["different_final_predictions"] == different, "Invalid count of changed predictions")
        for score in ("strict", "acceptable"):
            gains = losses = 0
            for record_id, (_, target, supported) in membership.items():
                accepted = (target,) if score == "strict" else supported
                before, after = old[record_id] in accepted, new[record_id] in accepted
                gains += after and not before
                losses += before and not after
            verify(pairs[f"{score}_improved"] == gains and pairs[f"{score}_regressed"] == losses,
                   f"Invalid paired changes: {m}, {score}")
    ids = json.dumps(sorted(membership),ensure_ascii=False,separators=(",",":")).encode()
    verify(sha256(ids).hexdigest() == report["protocol"]["validation_ids"], "Validation ID hash differs")
    verify({meta[0] for meta in membership.values()} == set(report["protocol"]["groups"]),
           "Validation groups differ")
    return report["models"]


def render(directory=OUT):
    models = checked_results(directory)
    summary = []
    for m in METHODS:
        for a in ARMS:
            result = models[m][a]
            overall = result["overall"]
            obf = result["counts"]["per_class"]["obfuscated"]
            summary.append(dict(model=m, arm=a, n=overall["rows"], macro_f1=overall["macro_f1"],
                                gate_fpr=overall["gate"]["fpr"], gate_recall=overall["gate"]["recall"],
                                strict_obfuscated_recall=obf["strict"]/obf["support"],
                                acceptable_obfuscated_recall=obf["acceptable"]/obf["support"],
                                acceptable_accuracy=overall["acceptable_accuracy"]))
    with (directory/"validation_summary.csv").open("w",encoding="utf-8",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=summary[0].keys(),lineterminator="\n")
        writer.writeheader()
        writer.writerows(summary)
    fig, axes = plt.subplots(1,2,figsize=(12,5.6),sharey=True)
    fig.subplots_adjust(left=.16,right=.95,top=.72,bottom=.24,wspace=.27)
    fig.text(.035,.925,"Влияние журналов заявки на качество классификации",fontsize=19,weight="bold")
    strict_counts = [models[m][a]["counts"]["per_class"]["obfuscated"]["strict"] for m in METHODS for a in ARMS]
    strict_range = str(min(strict_counts)) if min(strict_counts) == max(strict_counts) else f"{min(strict_counts)}–{max(strict_counts)}"
    fig.text(.035, .855, f"Валидация на 1 200 событиях MySQL. Верная метка «обфускация» у шести вариантов — "
             f"{strict_range} из 150 случаев.", fontsize=11, color="#424E59")
    colors = ("#626F78","#007973")
    max_fpr = max(r["gate_fpr"] for r in summary)
    fpr_ticks = MaxNLocator(nbins=4, steps=[1, 2, 5, 10]).tick_values(0, max(max_fpr, .01))
    for ax, metric, title in zip(axes,("macro_f1","gate_fpr"),
                                 ("Macro-F1 по пяти классам","Ложные тревоги на 600 штатных запросах"),strict=True):
        ax.set_title(title,fontsize=12,weight="bold",loc="left",pad=12)
        for i,m in enumerate(METHODS):
            old,new = [r[metric] for r in summary if r["model"] == m]
            ax.plot([old,new],[i-.07,i+.07],color="#A5B0B5",lw=2,zorder=2)
            for value,y,delta,color in ((old,i-.07,10,colors[0]),(new,i+.07,-16,colors[1])):
                ax.scatter(value,y,s=47,zorder=3,color=color)
                num = f"{value:.3f}" if metric == "macro_f1" else f"{100*value:.2f} %"
                ax.annotate(num.replace(".",","),(value,y),xytext=(0,delta),textcoords="offset points",
                            color=color,ha="center",fontsize=9)
        ax.set(ylim=(2.51,-.5),yticks=range(3),yticklabels=list(METHODS.values()))
        if metric == "macro_f1":
            ax.set(xlim=(-.035, 1.035), xticks=[0, .25, .5, .75, 1])
            ax.xaxis.set_major_formatter(FuncFormatter(lambda x,pos:f"{x:g}".replace(".",",")))
        else:
            ax.set(xlim=(-.035*fpr_ticks[-1], 1.035*fpr_ticks[-1]), xticks=fpr_ticks)
            ax.xaxis.set_major_formatter(FuncFormatter(lambda x,pos:f"{100*x:g} %"))
        ax.set_axisbelow(True)
        ax.grid(axis="x",color="#E1E5E8")
        ax.tick_params(length=0,pad=6)
        for spine in ax.spines.values():
            spine.set_visible(False)
    handles = [Line2D([],[],color=c,linestyle="",marker="o") for c in colors]
    fig.legend(handles,list(ARMS.values()),loc="lower center",bbox_to_anchor=(.5,.105),ncol=2,frameon=False)
    fig.text(.035,.052,"900 событий трёх новых семейств операций и 300 из прежней валидации Superviz26.",
             color="#424E59",fontsize=10)
    destination = directory/"validation_comparison.png"
    fig.savefig(destination,dpi=165,facecolor="white")
    plt.close(fig)
    return destination


def check_training_recall(directory=OUT):
    """Replay only the training obfuscations through the exact frozen bundles."""
    import joblib
    from mysql_study_model_input import study_matrices
    from mysql_study_training_features import training_contracts
    from register_mysql_study_training import load_training
    from storage import Storage
    from train_mysql_reference_study import issue_predictions

    metrics = checked_results(directory)
    freeze_path = directory / "freeze.json"
    protocol = json.loads((directory / "validation.json").read_bytes())["protocol"]
    verify(sha256(freeze_path.read_bytes()).hexdigest() == protocol["freeze"], "Model freeze differs")
    models = json.loads(freeze_path.read_bytes())["models"]
    store = Storage()
    training = [r for r in load_training(store) if r["target"] == "obfuscated"]
    verify(len(training) == 700, "Unexpected training obfuscation cohort")
    contracts = training_contracts()
    for method in METHODS:
        for arm in ARMS:
            bundle = joblib.load(store.get_artifact(models[method][arm]))
            verify((bundle["method"], bundle["arm"]) == (method, arm), "Wrong model bundle")
            gate = study_matrices(training, contracts, bundle["gate_encoder"])
            typer = study_matrices(training, contracts, bundle["type_encoder"])
            predictions = issue_predictions(bundle, training, gate, typer)
            final_correct = sum(r["prediction"] == "obfuscated" for r in predictions)
            type_correct = sum(r["type_if_flagged"] == "obfuscated" for r in predictions)
            val = metrics[method][arm]["overall"]["per_class"]["obfuscated"]
            n = val["support"]
            yield dict(model=method, arm=arm, train_n=len(training), train_final=final_correct,
                       train_type_only=type_correct, validation_n=n, validation_final=round(n * val["recall"]),
                       validation_type_only=round(n * val["type_recall_given_true_attack"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-training-recall", action="store_true",
                        help="Replay training obfuscations and compare gate plus typer with the typer alone.")
    if parser.parse_args().check_training_recall:
        for result in check_training_recall():
            print(json.dumps(result))
    else:
        print(render())
