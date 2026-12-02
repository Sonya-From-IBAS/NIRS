"""Compare the original and repaired detectors out of fold on training groups only."""
import json
from collections import Counter, defaultdict
from pathlib import Path

from ml_models import new_classifier
from mysql_superviz_registry import install_snapshot
from storage import ROOT, Storage, digest
from train_mysql_grouped import (
    LABELS, OUT as BASELINE, VERSION, as_json, attach_reference, check_disjoint,
    encode, infer, metrics, prediction_bytes, read_role,
)


OUT = ROOT / "results/mysql_policy_repair"


def allocate_folds(train):
    """Keep one contextual component per fold; distribute public operations by application."""
    groups = defaultdict(list)
    for row in train:
        groups[row["group"]].append(row)
    contextual = sorted(group for group, rows in groups.items()
                        if any(r["target"] not in ("sqli", "legit") for r in rows))
    if len(contextual) != 4:
        raise ValueError("The fixed protocol expects four training components with contextual attacks")
    folds = [[g] for g in contextual]
    sizes = [Counter() for _ in folds]
    counts = {g:Counter(r["input"]["application"] for r in rows)
              for g, rows in groups.items() if g not in contextual}
    for group in sorted(counts, key=lambda g:(-sum(counts[g].values()), g)):
        count = counts[group]
        # Increment in the sum of squared per-application loads if this group goes here.
        index = min(range(len(folds)), key=lambda i:(
            sum(2 * sizes[i][app] * n + n*n for app, n in count.items()),
            sum(sizes[i].values()), i,
        ))
        sizes[index].update(count)
        folds[index].append(group)
    return folds


def fit_baseline(train, method, config):
    attacks = [r for r in train if r["target"] != "legit"]
    options = config["view"], config["tfidf"]
    gate_encoder, gate_x = encode(train, *options)
    type_encoder, type_x = encode(attacks, *options)
    gate = new_classifier(method, config["parameters"]).fit(gate_x, [int(r["target"] != "legit") for r in train])
    typer = new_classifier(method, config["parameters"]).fit(type_x, [r["target"] for r in attacks])
    return dict(view=config["view"], tfidf=config["tfidf"], threshold=config["threshold"],
                gate_encoder=gate_encoder, type_encoder=type_encoder, gate=gate, typer=typer)


def run(store, output=OUT):
    from train_mysql_policy_repair import fit_joint, infer_repaired

    frozen_bytes = (BASELINE / "freeze.json").read_bytes().replace(b"\r\n", b"\n")
    frozen = json.loads(frozen_bytes)
    train = read_role(store, "train")
    folds = allocate_folds(train)
    files = ("check_mysql_policy_folds.py", "mysql_policy_features.py", "train_mysql_policy_repair.py",
             "train_mysql_grouped.py", "ml_models.py")
    protocol = dict(release=VERSION, selection="fixed settings, previously selected on grouped validation",
                    split="training components only; one contextual component per fold plus disjoint public operations",
                    folds=folds, ids=digest(as_json(sorted(r["id"] for r in train))),
                    baseline_freeze=digest(frozen_bytes),
                    code={f:digest((ROOT/"src"/f).read_bytes().replace(b"\r\n",b"\n")) for f in files})
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    dest, predictions = output/"training_folds.json", output/"training_predictions.csv.gz"
    if dest.exists():
        existing = json.loads(dest.read_bytes())
        if existing["protocol"] != protocol or digest(predictions.read_bytes()) != existing["prediction_sha256"]:
            raise ValueError("Different inputs or implementation for an existing training-fold run")
        return existing
    results = {"baseline":defaultdict(list), "repaired":defaultdict(list)}
    by_fold = []
    for number, holdout in enumerate(folds, start=1):
        held = set(holdout)
        fit = [r for r in train if r["group"] not in held]
        score = [r for r in train if r["group"] in held]
        check_disjoint(fit, score)
        if any({r["target"] for r in subset} != set(LABELS) for subset in (fit, score)):
            raise ValueError("Incomplete class coverage in training fold")
        report = dict(fold=number, evaluated=len(score), rows_by_class=dict(Counter(r["target"] for r in score)),
                      baseline={}, repaired={})
        for method, config in sorted(frozen["models"].items()):
            baseline = fit_baseline(fit, method, config)
            joint = fit_joint(fit, method, config)
            new = dict(baseline=baseline, joint=joint)
            for name, outputs in (("baseline", infer(baseline, score)), ("repaired", infer_repaired(new, score))):
                pred = attach_reference(score, name+"/"+method, outputs)
                results[name][method].extend(pred)
                report[name][method] = metrics(pred)
        by_fold.append(report)
        print(f"Finished training fold {number}/{len(folds)} ({len(score)} observations)", flush=True)
    pooled, all_predictions = {}, []
    ids = {r["id"] for r in train}
    for name, methods in results.items():
        pooled[name] = {}
        for method, rows in methods.items():
            if len(rows) != len(ids) or {r["id"] for r in rows} != ids:
                raise ValueError("Each observation must be held out exactly once per detector")
            pooled[name][method] = metrics(rows)
            all_predictions.extend(rows)
    pred_bytes = prediction_bytes(all_predictions)
    result = dict(protocol=protocol, by_fold=by_fold, pooled=pooled, prediction_sha256=digest(pred_bytes))
    install_snapshot(predictions, pred_bytes)
    install_snapshot(dest, as_json(result))
    return result


if __name__ == "__main__":
    report = run(Storage())
    print({k:{n:round(r["macro_f1"], 4) for n,r in v.items()} for k,v in report["pooled"].items()})
