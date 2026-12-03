"""Fit group-held-out MySQL typers, freeze one candidate per family, then replay open validation."""
import argparse
import csv
import gzip
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np

from check_mysql_study_type_transfer import LABELS, measures, predictions_csv, training_folds
from ml_models import binary_scores, new_classifier
from mysql_reference_features import REFERENCE_FEATURE_NAMES
from mysql_study_model_input import fit_study_encoder, study_matrices
from mysql_study_training_features import training_contracts
from mysql_study_transfer_candidates import build_views, summarize_coverage
from mysql_superviz_registry import install_snapshot
from register_mysql_study_training import PUBLIC_DOMAINS, VERSION as TRAIN, load_training
from storage import ROOT, Storage, digest
import train_mysql_grouped as grouped
from train_mysql_reference_study import METHODS, cohort, id_digest, key, paired_changes, slice_counts, source_hash


OUT = ROOT / "results/mysql_study_type_candidates"
PARENT = ROOT / "results/mysql_reference_study_v1"
PREVIOUS_OOF = ROOT / "results/mysql_reference_transfer_audit"
BASE = "legacy_full"


def protected_types(baseline, model, matrix):
    """Keep the original SQLi branch in both directions. Rank only other types on its complement."""
    baseline = np.asarray(baseline)
    classes = np.asarray(model.classes_)
    if set(classes) != set(LABELS) or not set(baseline) <= set(LABELS):
        raise ValueError("Invalid SQLi route or new classifier classes")
    scores = (model.decision_function(matrix) if hasattr(model, "decision_function")
              else model.predict_proba(matrix))
    if scores.shape != (len(baseline), len(classes)) or not np.isfinite(scores).all():
        raise ValueError("Invalid attack-type scores")
    contextual = np.flatnonzero(classes != "sqli")
    labels = classes[contextual[np.argmax(scores[:, contextual], axis=1)]]
    return np.where(baseline == "sqli", "sqli", labels).tolist()


def selection_counts(metrics):
    return dict(tp=metrics["classes"]["obfuscated"]["correct"],
                fp_fault=metrics["technical_faults_called_obfuscated"],
                fp_all_base=metrics["ordinary_called_obfuscated"])


def nominate(metrics, candidates, plan):
    counts = {arm: selection_counts(metrics[arm]) for arm in (BASE, *candidates)}
    base = counts[BASE]
    order = plan["tie_order"]
    n_fault, n_obf = plan["selection"]["ordinary_faults"], plan["selection"]["obfuscated"]
    improved = [arm for arm in candidates if
                counts[arm]["tp"] >= base["tp"] and counts[arm]["fp_fault"] <= base["fp_fault"]
                and counts[arm]["fp_all_base"] <= base["fp_all_base"] and
                (counts[arm]["tp"] > base["tp"] or counts[arm]["fp_fault"] < base["fp_fault"])]
    if improved:
        winner = min(improved, key=lambda a: (-counts[a]["tp"], counts[a]["fp_fault"], counts[a]["fp_all_base"], order.index(a)))
        status = "improves_with_guards"
    else:
        winner = min(candidates, key=lambda a: (-(n_fault*counts[a]["tp"] - n_obf*counts[a]["fp_fault"]),
                                                 counts[a]["fp_all_base"], -counts[a]["tp"], order.index(a)))
        status = "exploratory"
    return dict(arm=winner, status=status, counts=counts[winner], baseline=base)


def inputs(rows, catalog, encoder, transform):
    raw = [r["input"] for r in rows]
    matrices = transform(raw, catalog, encoder)
    reference = matrices.reference_features
    expected = [[r["study_features"][k] for k in REFERENCE_FEATURE_NAMES] for r in rows]
    if not np.array_equal(reference.toarray(), expected):
        raise ValueError("Predecision evidence differs from registered observations")
    return build_views(raw, encoder, reference, matrices.with_journal)


def read_prediction_archive(path, checksum):
    content = path.read_bytes()
    if digest(content) != checksum:
        raise ValueError(f"Different prediction archive: {path.name}")
    return list(csv.DictReader(io.StringIO(gzip.decompress(content).decode())))


def frozen_baseline(store, freeze, method):
    artifact = freeze["models"][method]["with_journal"]
    bundle = joblib.load(store.get_artifact(artifact))
    if (bundle["method"], bundle["arm"]) != (method, "with_journal"):
        raise ValueError("Baseline artifact has the wrong model family or input")
    return bundle


def study_spec(output):
    source = (output / "protocol.json").read_bytes()
    frozen = (PARENT / "freeze.json").read_bytes()
    plan = json.loads(source)
    if plan["baseline"] != BASE or plan["arm"] != "with_journal" or digest(frozen) != plan["freeze_sha256"]:
        raise ValueError("Frozen experiment does not match the predeclared protocol")
    spec = dict(protocol_sha256=digest(source), model_freeze_sha256=digest(frozen),
                feature_code=source_hash("mysql_study_transfer_candidates.py"),
                runner_code=source_hash("run_mysql_study_type_candidates.py"))
    return plan, spec, json.loads(frozen)


def type_metrics(rows, guesses):
    result = measures(rows, guesses)
    result["ordinary_nonfault"] = result["ordinary_attacks"] - result["ordinary_technical_faults"]
    result["nonfault_called_obfuscated"] = result["ordinary_called_obfuscated"] - result["technical_faults_called_obfuscated"]
    return result


def fit_challengers(store, training, freeze, selections, spec):
    rows = [r for r in training if r["target"] != "legit"]
    if id_digest(rows) != freeze["protocol"]["typer_train_ids"]:
        raise ValueError("Attack-type training membership changed")
    observations = training_contracts()
    with TemporaryDirectory() as temporary:
        for method, pick in selections.items():
            baseline = frozen_baseline(store, freeze, method)
            arm = pick["arm"]
            x = inputs(rows, observations, baseline["type_encoder"], study_matrices)
            estimator = new_classifier(method, freeze["protocol"]["configuration"][method]["parameters"])
            estimator.fit(x[arm], [r["target"] for r in rows])
            parent_id = freeze["models"][method]["with_journal"]
            bundle = dict(method=method, arm=arm, typer=estimator, baseline_artifact=parent_id, protocol=spec)
            path = Path(temporary) / f"{method}.joblib"
            joblib.dump(bundle, path, compress=3)
            pick["artifact"] = store.register_artifact(path)


def oof(store, output=OUT):
    plan, spec, freeze = study_spec(output)
    arms = {m:[BASE, *plan["candidates"][m]] for m in METHODS}
    training = load_training(store)
    cohort(training, "train", 700)
    if freeze["protocol"]["train_release"] != TRAIN or id_digest(training) != freeze["protocol"]["train_ids"]:
        raise ValueError("Training release differs from the original experiment")
    prior = (PREVIOUS_OOF / "type_oof.json").read_bytes()
    old = json.loads(prior)
    if (digest(prior) != plan["prior_oof_sha256"] or old["predictions_sha256"] != plan["prior_oof_predictions_sha256"]
            or old["freeze_sha256"] != spec["model_freeze_sha256"]):
        raise ValueError("Incompatible historical OOF baseline")
    old_votes = read_prediction_archive(PREVIOUS_OOF / "type_oof_predictions.csv.gz", old["predictions_sha256"])
    baseline = {r["id"]: r for r in old_votes}
    if len(baseline) != len(old_votes):
        raise ValueError("Duplicate historical OOF ID")
    assessed, folds = [], {}
    votes = {f"{m}/{arm}": [] for m in METHODS for arm in arms[m]}
    catalog = training_contracts()
    for group, fit, held in training_folds(training):
        encoder = fit_study_encoder(fit)
        fit_x = inputs(fit, catalog, encoder, study_matrices)
        held_x = inputs(held, catalog, encoder, study_matrices)
        ref = old["folds"][group]
        if id_digest(fit) != ref["fit_ids_sha256"] or id_digest(held) != ref["held_ids_sha256"]:
            raise ValueError("Fold membership differs from historical OOF")
        if any((r["target"], group) != (baseline[r["id"]]["target"], baseline[r["id"]]["group"]) for r in held):
            raise ValueError("OOF reference labels or group differ")
        fold = dict(fit_ids_sha256=id_digest(fit), held_ids_sha256=id_digest(held), methods={})
        for method in METHODS:
            original = [baseline[r["id"]][f"{method}/full"] for r in held]
            foldscores = {}
            for arm in arms[method]:
                labels = original
                if arm != BASE:
                    model = new_classifier(method, freeze["protocol"]["configuration"][method]["parameters"])
                    model.fit(fit_x[arm], [r["target"] for r in fit])
                    labels = protected_types(original, model, held_x[arm])
                votes[f"{method}/{arm}"].extend(labels)
                foldscores[arm] = type_metrics(held, labels)
            fold["methods"][method] = foldscores
        assessed.extend(held)
        folds[group] = fold
    if len(folds) != 4 or len(assessed) != 2100 or len({r["id"] for r in assessed}) != 2100 or set(baseline) != {r["id"] for r in assessed}:
        raise ValueError("Incomplete OOF coverage")
    pooled = {m: {a:type_metrics(assessed, votes[f"{m}/{a}"]) for a in arms[m]} for m in METHODS}
    for variants in pooled.values():
        base = variants[BASE]
        if (base["classes"]["obfuscated"]["support"], base["ordinary_technical_faults"], base["ordinary_nonfault"]) != (700,369,1031):
            raise ValueError("Wrong selection denominators")
    chosen = {m:nominate(pooled[m], plan["candidates"][m], plan) for m in METHODS}
    fit_challengers(store, training, freeze, chosen, spec)
    pred_hash = install_snapshot(output / "oof_predictions.csv.gz", predictions_csv(assessed, votes))
    report = dict(protocol=spec, protocol_sha256=spec["protocol_sha256"], conditional_labels=list(LABELS),
                  train_ids_sha256=id_digest(training), oof_ids_sha256=id_digest(assessed),
                  training_attack_coverage=summarize_coverage([r for r in training if r["target"] != "legit"]),
                  predictions_sha256=pred_hash, historical_votes_sha256=old["predictions_sha256"],
                  folds=folds, pooled=pooled, selected=chosen)
    install_snapshot(output / "oof.json", grouped.as_json(report))
    return report


def population_metrics(rows, decisions):
    attacks = [(r, d) for r, d in zip(rows, decisions, strict=True) if r["target"] != "legit"]
    conditional = type_metrics([r for r, _ in attacks], [d["type_if_flagged"] for _, d in attacks])
    all_totals = slice_counts(decisions)
    labels = grouped.LABELS
    counts = {(t, p):0 for t in labels for p in labels}
    for r in decisions:
        counts[r["target"], r["prediction"]] += 1
    counts_by_class = [[counts[t, p] for p in labels] for t in labels]
    fault_wrong = sum(d["prediction"] == "obfuscated" and r["target"] in ("privilege", "exfiltration")
                      and r["study_reference"]["cause"] == "technical_fault" for r, d in attacks)
    all_totals.update(confusion=counts_by_class, ordinary_attacks=conditional["ordinary_attacks"],
                      ordinary_called_obfuscated=all_totals["basic_attack_as_obfuscated"],
                      ordinary_technical_faults=conditional["ordinary_technical_faults"],
                      technical_faults_called_obfuscated=fault_wrong,
                      nonfault_called_obfuscated=all_totals["basic_attack_as_obfuscated"] - fault_wrong)
    obf = labels.index("obfuscated")
    tp = counts_by_class[obf][obf]
    predicted = sum(ctr[obf] for ctr in counts_by_class)
    support = sum(counts_by_class[obf])
    all_totals["obfuscated"] = dict(correct=tp, predicted=predicted, support=support,
                                    precision=tp/predicted if predicted else None, recall=tp/support if support else None,
                                    f1=2*tp/(support+predicted) if support+predicted else None)
    return dict(type_only=conditional, end_to_end=all_totals)


def populations(rows):
    groups = {"all": list(range(len(rows))), "context": [], "superviz26": []}
    for i, row in enumerate(rows):
        app = row["input"]["application"]
        groups["superviz26" if app.lower() in PUBLIC_DOMAINS else "context"].append(i)
        groups.setdefault(app, []).append(i)
    if (len(groups["all"]),len(groups["context"]),len(groups["superviz26"])) != (1200,900,300):
        raise ValueError("Unexpected validation source counts")
    return groups


def compare_to_archive(method, original, changed, archive):
    historical = {r["id"]:r for r in archive if r["method"] == key(method, "with_journal")}
    if len(historical) != len(original) or set(historical) != {r["id"] for r in original}:
        raise ValueError("Validation IDs differ from original predictions")
    for prior, candidate in zip(original, changed, strict=True):
        ref = historical[prior["id"]]
        if (ref["target"] != prior["target"] or ref["group"] != prior["group"]
                or set(json.loads(ref["supported_tags"])) != set(prior["supported_tags"])
                or ref["type_if_flagged"] != prior["type_if_flagged"] or ref["prediction"] != prior["prediction"]
                or int(ref["gate_prediction"]) != prior["gate_prediction"] or float(ref["gate_score"]) != prior["gate_score"]):
            raise ValueError("Frozen baseline does not replay the published validation prediction")
        if (candidate["id"] != prior["id"] or candidate["gate_prediction"] != prior["gate_prediction"]
                or candidate["gate_score"] != prior["gate_score"]
                or (candidate["type_if_flagged"] == "sqli") != (prior["type_if_flagged"] == "sqli")
                or (candidate["prediction"] == "sqli") != (prior["prediction"] == "sqli")):
            raise ValueError("Protected gate or SQLi decision changed")


def validate(store, output=OUT):
    from mysql_study_validation_features import validation_contracts, validation_matrices
    from register_mysql_study_validation import load_validation

    plan, spec, freeze = study_spec(output)
    prior_bytes = (output / "oof.json").read_bytes()
    oof_report = json.loads(prior_bytes)
    if oof_report["protocol"] != spec or digest((output / "oof_predictions.csv.gz").read_bytes()) != oof_report["predictions_sha256"]:
        raise ValueError("The fixed methodology or OOF predictions changed after nomination")
    bundles = {}
    for m in METHODS:
        pick = oof_report["selected"][m]
        expected = nominate(oof_report["pooled"][m], plan["candidates"][m], plan)
        if any(pick[k] != value for k, value in expected.items()):
            raise ValueError("OOF choice differs from the predeclared rule")
        candidate = joblib.load(store.get_artifact(pick["artifact"]))
        if (candidate["method"] != m or candidate["arm"] != pick["arm"] or candidate["protocol"] != spec
                or candidate["baseline_artifact"] != freeze["models"][m]["with_journal"]):
            raise ValueError("Wrong challenger artifact")
        bundles[m] = frozen_baseline(store, freeze, m), candidate

    validation = load_validation(store)
    cohort(validation, "validation", 150)
    catalog = validation_contracts()
    scopes = populations(validation)
    published = json.loads((PARENT / "validation.json").read_bytes())
    if (published["protocol"]["validation_ids"] != id_digest(validation)
            or published["protocol"]["freeze"] != spec["model_freeze_sha256"]
            or published["predictions"] != plan["prior_validation_predictions_sha256"]):
        raise ValueError("Validation cohort, predictions or parent models changed")
    archive = read_prediction_archive(PARENT / "validation_predictions.csv.gz", published["predictions"])
    all_records, results, changes = [], {}, {}
    for method, (baseline, challenger) in bundles.items():
        gate = validation_matrices([r["input"] for r in validation], catalog, baseline["gate_encoder"])
        gate_scores = binary_scores(baseline["gate"], gate.with_journal)
        x = inputs(validation, catalog, baseline["type_encoder"], validation_matrices)
        original = baseline["typer"].predict(x[BASE]).tolist()
        arm = challenger["arm"]
        new = protected_types(original, challenger["typer"], x[arm])
        paired = {}
        results[method] = {}
        for variant, labels in ((BASE, original), (arm, new)):
            records = grouped.predictions(validation, f"{method}/{variant}", gate_scores, labels, baseline["threshold"])
            paired[variant] = records
            results[method][variant] = dict(overall=grouped.metrics(records), population={
                scope:population_metrics([validation[i] for i in indices], [records[i] for i in indices])
                for scope, indices in scopes.items()})
            all_records.extend(records)
        compare_to_archive(method, paired[BASE], paired[arm], archive)
        changes[method] = paired_changes(paired[BASE], paired[arm])
    checksum = install_snapshot(output / "validation_predictions.csv.gz", grouped.prediction_bytes(all_records))
    report = dict(protocol=spec, protocol_sha256=spec["protocol_sha256"], oof_sha256=digest(prior_bytes),
                  validation_ids_sha256=id_digest(validation), baseline_predictions_sha256=published["predictions"],
                  predictions_sha256=checksum, conditional_labels=list(LABELS), final_labels=list(grouped.LABELS),
                  selected=oof_report["selected"], models=results, changes=changes,
                  validation_context_attack_coverage=summarize_coverage(
                      [validation[i] for i in scopes["context"] if validation[i]["target"] != "legit"]))
    install_snapshot(output / "validation.json", grouped.as_json(report))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("oof", "validation"), required=True)
    phase = parser.parse_args().phase
    report = oof(Storage()) if phase == "oof" else validate(Storage())
    for method, pick in report["selected"].items():
        print(method, pick["arm"], pick["status"], pick["counts"])
