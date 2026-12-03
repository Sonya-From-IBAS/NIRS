"""Train-only comparison of equally sized original and policy-replacement attack typers."""
import json
from collections import Counter

import numpy as np
from scipy.sparse import csr_matrix, hstack

from check_mysql_study_type_transfer import predictions_csv, training_folds
from ml_models import new_classifier
from mysql_policy_coverage_rule import pilot_features
from mysql_reference_features import REFERENCE_FEATURE_NAMES
from mysql_study_model_input import fit_study_encoder, study_matrices
from mysql_study_training_features import study_contract_key, training_contracts
from mysql_study_transfer_candidates import build_views
from mysql_superviz_registry import install_snapshot
from register_mysql_study_training import VERSION, load_training
from run_mysql_study_type_candidates import BASE, OUT as PRIOR, protected_types, read_prediction_archive, type_metrics
from storage import ROOT, Storage, digest
from train_mysql_grouped import as_json
from train_mysql_reference_study import METHODS, cohort, id_digest, source_hash


OUT = ROOT / "results/mysql_policy_coverage_pilot_v1"
FREEZE = ROOT / "results/mysql_reference_study_v1/freeze.json"
ARMS = ("original", "replacement")


def fold_inputs(fit, held, alternatives):
    """Keep attack slots and their ordering; leave the entire held component out of both fits."""
    groups = {r["group"] for r in held}
    fit_ids = [r["id"] for r in fit]
    held_ids = {r["id"] for r in held}
    if (len(groups) != 1 or any(r["group"] in groups for r in fit)
            or len(fit_ids) != len(set(fit_ids)) or len(held_ids) != len(held)
            or held_ids.intersection(fit_ids)):
        raise ValueError("Invalid held component or overlapping fit slots")
    for row in [*fit, *held]:
        if row["study_reference"]["role"] != "train" or row["target"] == "legit":
            raise ValueError("Attack-type folds require training attacks")
        alt = alternatives.get(row["id"])
        if alt is not None and any(alt[k] != row[k] for k in row if k != "input"):
            raise ValueError("Replacement changed slot identity, component or reference")
    replacement = [alternatives.get(r["id"], r) for r in fit]
    paired_indices = [i for i, r in enumerate(held) if r["id"] in alternatives]
    return replacement, paired_indices


def feature_views(rows, catalog, encoder):
    raw = [r["input"] for r in rows]
    matrices = study_matrices(raw, catalog, encoder)
    facts = matrices.reference_features.toarray()
    # Rebuild the alternate contract decision from observations; the frozen training
    # transform already derives the original contracts and the portable policy block.
    for i, item in enumerate(raw):
        if isinstance(item.get("policy"), dict) and "format" in item["policy"]:
            observed = pilot_features(item, catalog.get(study_contract_key(item)))
            facts[i] = [observed[k] for k in REFERENCE_FEATURE_NAMES]
    expected = [[r["study_features"][k] for k in REFERENCE_FEATURE_NAMES] for r in rows]
    if not np.array_equal(facts, expected):
        raise ValueError("Derived contract or journal facts differ from the registered slot")
    reference = csr_matrix(facts)
    full = hstack([matrices.with_journal[:, :-len(REFERENCE_FEATURE_NAMES)], reference], format="csr")
    return build_views(raw, encoder, reference, full)


def paired_results(rows, known, alternate):
    if len(known) != len(rows) or len(alternate) != len(rows):
        raise ValueError("Paired prediction counts differ")
    return dict(known=type_metrics(rows, known), alternate=type_metrics(rows, alternate),
                changed=sum(a != b for a,b in zip(known, alternate)),
                gained=sum(a != r["target"] == b for a,b,r in zip(known, alternate, rows)),
                lost=sum(a == r["target"] != b for a,b,r in zip(known, alternate, rows)))


def run(output=OUT):
    from prepare_mysql_policy_coverage_pilot import build_pairs, require_registered_pairs

    store = Storage()
    training = load_training(store)
    cohort(training, "train", 700)
    freeze_bytes = FREEZE.read_bytes()
    config = json.loads(freeze_bytes)["protocol"]
    prior_bytes = (PRIOR / "oof.json").read_bytes()
    prior = json.loads(prior_bytes)
    if (prior["protocol"]["model_freeze_sha256"] != digest(freeze_bytes) or config["train_release"] != VERSION
            or id_digest(training) != prior["train_ids_sha256"] or id_digest(training) != config["train_ids"]):
        raise ValueError("Historical configuration or training cohort differs")
    archived = read_prediction_archive(PRIOR / "oof_predictions.csv.gz", prior["predictions_sha256"])
    previous = {r["id"]:r for r in archived}
    if len(previous) != len(archived):
        raise ValueError("Duplicate historical OOF ID")
    views = {m:prior["selected"][m]["arm"] for m in METHODS}
    catalog = training_contracts()
    pairs = build_pairs(training, catalog)
    pair_sha = require_registered_pairs(store, pairs)
    alternatives = {parent["id"]:alt for parent, alt in pairs if parent["target"] != "legit"}
    if len(pairs) != 24 or len(alternatives) != 16:
        raise ValueError("Expected 16 attack and eight legitimate pairs")
    assessed, pair_rows, folds = [], [], {}
    votes = {f"{m}/{a}":[] for m in METHODS for a in ARMS}
    pair_votes = {f"{key}/{side}":[] for key in votes for side in ("known", "alternate")}
    for group, fit, held in training_folds(training):
        revised, indices = fold_inputs(fit, held, alternatives)
        history = prior["folds"][group]
        if (len(indices) != 4 or sum(r["id"] in alternatives for r in fit) != 12
                or id_digest(fit) != history["fit_ids_sha256"] or id_digest(held) != history["held_ids_sha256"]
                or any((previous[r["id"]]["group"], previous[r["id"]]["target"]) != (group,r["target"]) for r in held)):
            raise ValueError("Unexpected fold composition or held-out group")
        probes = [alternatives[held[i]["id"]] for i in indices]
        assessed.extend(held)
        pair_rows.extend(held[i] for i in indices)
        fold = dict(fit_ids_sha256=id_digest(fit), held_ids_sha256=id_digest(held), fit_counts=dict(Counter(
            r["target"] for r in fit)), held=len(held), replaced=12, paired_held_ids=[p["id"] for p in probes],
            methods={m:{} for m in METHODS})
        for arm, fit_rows in zip(ARMS, (fit, revised), strict=True):
            encoder = fit_study_encoder(fit_rows)
            fit_x = feature_views(fit_rows, catalog, encoder)
            held_x = feature_views([*held, *probes], catalog, encoder)
            for method in METHODS:
                view = views[method]
                model = new_classifier(method, config["configuration"][method]["parameters"])
                model.fit(fit_x[view], [r["target"] for r in fit_rows])
                routes = [previous[r["id"]][f"{method}/{BASE}"] for r in held]
                guesses = protected_types(routes + [routes[i] for i in indices], model, held_x[view])
                known, alternate = guesses[:len(held)], guesses[len(held):]
                if arm == "original" and known != [previous[r["id"]][f"{method}/{view}"] for r in held]:
                    raise ValueError(f"{method} original predictions do not replay archived OOF")
                key = f"{method}/{arm}"
                votes[key].extend(known)
                pair_votes[key+"/known"].extend(known[i] for i in indices)
                pair_votes[key+"/alternate"].extend(alternate)
                fold["methods"][method][arm] = type_metrics(held, known)
        folds[group] = fold
    if (set(folds) != set(prior["folds"]) or len(folds) != 4 or len(previous) != 2100
            or len(assessed) != 2100 or len({r["id"] for r in assessed}) != 2100
            or id_digest(assessed) != prior["oof_ids_sha256"]
            or set(alternatives) != {r["id"] for r in pair_rows} or len(pair_rows) != 16):
        raise ValueError("Incomplete paired or historical OOF coverage")
    models = {}
    for method in METHODS:
        modes = {}
        for arm in ARMS:
            key = f"{method}/{arm}"
            modes[arm] = dict(common=type_metrics(assessed, votes[key]),
                              paired=paired_results(pair_rows, pair_votes[key+"/known"], pair_votes[key+"/alternate"]))
        if modes["original"]["common"] != prior["pooled"][method][views[method]]:
            raise ValueError(f"{method} original metrics differ from the historical archive")
        models[method] = modes
    output.mkdir(parents=True, exist_ok=True)
    pred_sha = install_snapshot(output/"transfer_oof_predictions.csv.gz", predictions_csv(assessed, votes))
    pairs_pred_sha = install_snapshot(output/"transfer_pair_predictions.csv.gz", predictions_csv(pair_rows, pair_votes))
    report = dict(release=VERSION, training_ids_sha256=id_digest(training), common_ids_sha256=id_digest(assessed),
                  paired_ids_sha256=id_digest(pair_rows), pair_release_row_sha256=pair_sha,
                  prior_oof_sha256=digest(prior_bytes), historical_predictions_sha256=prior["predictions_sha256"],
                  freeze_sha256=digest(freeze_bytes), runner_sha256=source_hash("run_mysql_policy_coverage_transfer.py"),
                  folds=folds, model_views=views, models=models,
                  parameters={m:config["configuration"][m]["parameters"] for m in METHODS},
                  common_predictions_sha256=pred_sha, pair_predictions_sha256=pairs_pred_sha,
                  scope="Conditional attack typing on four held training components. Each fit contains 700 SQLi. "
                        "The archived parent slot supplies its SQLi route for both policy representations. "
                        "No held SQLi, legitimate evaluation, official validation, test or external examples.")
    install_snapshot(output/"transfer_oof.json", as_json(report))
    return report


if __name__ == "__main__":
    for name, result in run()["models"].items():
        print(name, [(a, result[a]["common"]["classes"]["obfuscated"]["correct"],
                       result[a]["common"]["technical_faults_called_obfuscated"]) for a in ARMS], flush=True)
