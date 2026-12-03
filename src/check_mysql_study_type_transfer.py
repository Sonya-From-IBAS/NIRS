"""Leave out each connected contextual training group and compare attack typers."""
import csv
import gzip
import io
import json
from collections import Counter

import numpy as np
from sklearn.metrics import confusion_matrix

from ml_models import new_classifier
from mysql_reference_features import REFERENCE_FEATURE_NAMES
from mysql_study_model_input import fit_study_encoder, study_matrices
from mysql_study_training_features import training_contracts
from mysql_superviz_registry import install_snapshot
from register_mysql_study_training import PUBLIC_DOMAINS, VERSION, load_training
from storage import ROOT, Storage, digest
from train_mysql_grouped import as_json
from train_mysql_reference_study import METHODS, cohort, id_digest


OUT = ROOT / "results/mysql_reference_transfer_audit"
LABELS = ("sqli", "privilege", "exfiltration", "obfuscated")
ARMS = ("facts", "facts_sql", "full")


def training_folds(rows):
    attacks = [r for r in rows if r["target"] != "legit"]
    if len({r["id"] for r in rows}) != len(rows) or any(r["study_reference"]["role"] != "train" for r in rows):
        raise ValueError("Duplicate or non-training row in the study cohort")
    groups = set()
    for row in attacks:
        public = row["input"]["application"].lower() in PUBLIC_DOMAINS
        if row["target"] not in LABELS or public != (row["target"] == "sqli") or public == row["group"].startswith("ctx/"):
            raise ValueError("Training source, class and connected group are inconsistent")
        if not public:
            groups.add(row["group"])
    if not groups:
        raise ValueError("No contextual groups")
    for group in sorted(groups):
        fit = [r for r in attacks if r["group"] != group]
        held = [r for r in attacks if r["group"] == group]
        if set(r["target"] for r in fit) != set(LABELS):
            raise ValueError(f"Missing attack type in fit when holding out {group}")
        yield group, fit, held


def views(rows, contracts, encoder):
    matrices = study_matrices(rows, contracts, encoder)
    facts = matrices.reference_features
    expected = [[r["study_features"][k] for k in REFERENCE_FEATURE_NAMES] for r in rows]
    if not np.array_equal(facts.toarray(), expected):
        raise ValueError("Rebuilt predecision facts differ from their registered values")
    full = matrices.with_journal
    names = encoder.fitted["vector"].get_feature_names_out()
    # DictVectorizer and MaxAbsScaler act column by column. Dropping all context
    # columns here leaves exactly the vector the SQL/template/parameter view fits.
    numeric = [i for i, name in enumerate(names) if not name.startswith("context.")]
    clean_columns = numeric + list(range(len(names), full.shape[1]))
    return {"facts": facts, "facts_sql": full[:, clean_columns], "full": full}


def measures(rows, predicted):
    predicted = list(predicted)
    truth = [r["target"] for r in rows]
    if len(rows) != len(predicted) or not set(truth + predicted) <= set(LABELS):
        raise ValueError("Misaligned type predictions or an invalid label")
    cm = confusion_matrix(truth, predicted, labels=LABELS)
    classes = {}
    for i, label in enumerate(LABELS):
        correct, support, n_pred = int(cm[i, i]), int(cm[i].sum()), int(cm[:, i].sum())
        classes[label] = dict(support=support, predicted=n_pred, correct=correct,
                              precision=correct/n_pred if n_pred else None, recall=correct/support if support else None,
                              f1=2*correct/(support + n_pred) if support + n_pred else None)
    ordinary = [i for i, r in enumerate(rows) if r["target"] in ("privilege", "exfiltration")]
    faults = [i for i in ordinary if rows[i]["study_reference"].get("cause") == "technical_fault"]
    obf = [i for i, r in enumerate(rows) if r["target"] == "obfuscated"]
    return dict(confusion=cm.tolist(), rows=len(rows), classes=classes, accuracy=int(cm.trace())/len(rows),
                ordinary_attacks=len(ordinary), ordinary_called_obfuscated=sum(predicted[i] == "obfuscated" for i in ordinary),
                ordinary_technical_faults=len(faults),
                technical_faults_called_obfuscated=sum(predicted[i] == "obfuscated" for i in faults),
                obfuscated_acceptable=sum(predicted[i] in rows[i]["supported_tags"] for i in obf))


def predictions_csv(rows, guesses):
    stream = io.StringIO(newline="")
    columns = ["id", "group", "target"] + list(guesses)
    writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    for i, row in enumerate(rows):
        writer.writerow({k: row[k] for k in columns[:3]} | {k: v[i] for k, v in guesses.items()})
    compressed = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=compressed, mtime=0) as archive:
        archive.write(stream.getvalue().encode())
    return compressed.getvalue()


def run(output=OUT):
    training = load_training(Storage())
    cohort(training, "train", 700)
    freeze_path = ROOT / "results/mysql_reference_study_v1/freeze.json"
    previous = json.loads(freeze_path.read_bytes())["protocol"]
    if previous["train_release"] != VERSION or previous["train_ids"] != id_digest(training):
        raise ValueError("Training IDs differ from the frozen experiment")
    contracts = training_contracts()
    fold_reports, assessed = {}, []
    guesses = {f"{m}/{a}":[] for m in METHODS for a in ARMS}
    for group, fit, held in training_folds(training):
        encoder = fit_study_encoder(fit)
        fit_x, held_x = views(fit, contracts, encoder), views(held, contracts, encoder)
        train_labels = [r["target"] for r in fit]
        fold = dict(fit_ids_sha256=id_digest(fit), held_ids_sha256=id_digest(held),
                    fit_counts=dict(Counter(train_labels)), held_counts=dict(Counter(r["target"] for r in held)),
                    columns={a:x.shape[1] for a,x in fit_x.items()}, methods={})
        for method in METHODS:
            fold["methods"][method] = {}
            for arm in ARMS:
                model = new_classifier(method, previous["configuration"][method]["parameters"])
                model.fit(fit_x[arm], train_labels)
                labels = model.predict(held_x[arm]).tolist()
                fold["methods"][method][arm] = measures(held, labels)
                guesses[f"{method}/{arm}"].extend(labels)
        fold_reports[group] = fold
        assessed.extend(held)
    if (len(fold_reports) != 4 or len({r["id"] for r in assessed}) != 2100 or
            Counter(r["target"] for r in assessed) != {"privilege":700, "exfiltration":700, "obfuscated":700}):
        raise ValueError("Incomplete or overlapping held-out groups")
    report = dict(release=VERSION, freeze_sha256=digest(freeze_path.read_bytes()), seed=previous["seed"],
                  parameters={m:previous["configuration"][m]["parameters"] for m in METHODS}, labels=list(LABELS),
                  evaluated_ids_sha256=id_digest(assessed), reference_columns=list(REFERENCE_FEATURE_NAMES),
                  views=dict(facts="10 predecision operation, mandate and journal indicators",
                             facts_sql="facts plus masked SQL/template TF-IDF, structural SQL/template/delta and parameter blocks",
                             full="facts_sql plus the earlier portable policy relation block (context.*)"),
                  scope="Attack typer only. Each connected contextual training group is held out once. "
                        "All 700 training SQLi remain in every fit. No held-out SQLi, benign inputs or external data.",
                  folds=fold_reports, pooled={m:{a:measures(assessed, guesses[f"{m}/{a}"]) for a in ARMS} for m in METHODS})
    output.mkdir(parents=True, exist_ok=True)
    report["predictions_sha256"] = install_snapshot(output/"type_oof_predictions.csv.gz", predictions_csv(assessed, guesses))
    install_snapshot(output/"type_oof.json", as_json(report))
    return report


if __name__ == "__main__":
    result = run()
    for method, variants in result["pooled"].items():
        for arm, metrics in variants.items():
            print(method, arm, metrics["classes"]["obfuscated"], "false obfuscations", metrics["ordinary_called_obfuscated"])
