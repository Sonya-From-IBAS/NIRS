"""Use the published full-context study bundles unchanged on observable inputs."""
import csv
import gzip
import json

import joblib
import numpy as np
import scipy
import sklearn

from ml_models import binary_scores
from mysql_reference_features import REFERENCE_FEATURE_NAMES
from storage import Storage, file_hash
from train_mysql_grouped import decisions
from train_mysql_reference_study import EXPERIMENT, METHODS, OUT, TRAIN, id_digest, key, release_fingerprint, source_hash


ARM = "with_journal"
TYPES = {"privilege", "exfiltration", "obfuscated", "sqli"}
REFERENCE_FIELDS = {"id", "input", "group", "target", "reference", "diagnostic_reference", "supported_tags",
                    "study_reference", "witness", "witnesses", "primary_class"}


def _check_bundle(bundle, method, config, protocol):
    if (bundle["method"] != method or bundle["arm"] != ARM or bundle["threshold"] != config["threshold"]
            or list(bundle["gate"].classes_) != [0, 1] or set(bundle["typer"].classes_) != TYPES):
        raise ValueError(f"{method}: model identity, classes or threshold differs from freeze")
    widths = {}
    for estimator_name, encoder_name in (("gate", "gate_encoder"), ("typer", "type_encoder")):
        estimator = bundle[estimator_name]
        encoder = bundle[encoder_name]
        if (type(estimator).__name__ != {"RandomForest":"RandomForestClassifier"}.get(method, method)
                or any(estimator.get_params()[p] != value for p, value in config["parameters"].items())
                or encoder.sql_view != protocol["sql_view"] or encoder.with_text != protocol["tfidf"]):
            raise ValueError(f"{method}: unexpected estimator or encoder")
        f = encoder.fitted
        n_numeric = len(f["vector"].vocabulary_)
        n_words = len(f["tfidf"].vocabulary_)
        width = n_numeric + n_words + len(REFERENCE_FEATURE_NAMES)
        if (width != estimator.n_features_in_ or f["scale"].n_features_in_ != n_numeric
                or len(f["tfidf"].idf_) != n_words or n_words == 0):
            raise ValueError(f"{method}: estimator and fitted input columns differ")
        widths[estimator_name] = dict(input_columns=width, numeric_prefix=n_numeric, tfidf=n_words)
    return widths


def load_models(store=None):
    store = store or Storage()
    freeze_path = OUT / "freeze.json"
    freeze_hash = file_hash(freeze_path)
    frozen = json.loads(freeze_path.read_bytes())
    protocol = frozen["protocol"]
    versions = {"sklearn":sklearn.__version__, "numpy":np.__version__, "scipy":scipy.__version__}
    if (protocol["experiment"] != EXPERIMENT or protocol["train_release"] != TRAIN
            or set(frozen["models"]) != set(METHODS)
            or any(protocol[k] != version for k, version in versions.items())
            or any(source_hash(name) != expected for name, expected in protocol["code"].items())
            or release_fingerprint(store, TRAIN) != protocol["train_specification"]):
        raise ValueError("Frozen experiment, training release, software or preprocessing code differs")
    names = [key(m, ARM) for m in METHODS]
    with store.connect() as conn:
        registered = conn.execute("""SELECT model_name, artifact_id, input_mode, role, provenance
            FROM nirs.mysql_models WHERE release_id=%s AND model_name=ANY(%s)""", (TRAIN, names)).fetchall()
    by_name = {r["model_name"]:r for r in registered}
    if len(registered) != len(names) or set(by_name) != set(names):
        raise ValueError("The three study models must be present in the registry")
    if store.get_artifact(freeze_hash).read_bytes() != freeze_path.read_bytes():
        raise ValueError("Local and registered freeze differ")
    bundles, metadata = {}, {}
    for method in METHODS:
        row = by_name[key(method, ARM)]
        asset = frozen["models"][method][ARM]
        if (row["artifact_id"] != asset or row["input_mode"] != "context" or row["role"] != "challenger"
                or row["provenance"] != dict(experiment=EXPERIMENT, freeze=freeze_hash, arm=ARM)):
            raise ValueError(f"{method}: registry and published study manifest differ")
        # get_artifact verifies both the SHA-256 and the stored length before unpickling.
        bundle = joblib.load(store.get_artifact(asset))
        widths = _check_bundle(bundle, method, protocol["configuration"][method], protocol)
        bundles[method] = bundle
        metadata[method] = dict(model_name=row["model_name"], role=row["role"], artifact=asset,
                                threshold=bundle["threshold"], dimensions=widths)
    return bundles, dict(freeze_sha256=freeze_hash, experiment=EXPERIMENT, train_release=TRAIN,
                         arm=ARM, models=metadata, software=versions)


def predict(bundles, raw_inputs, matrix_builder=None):
    """Apply the original type prediction, binary threshold and final decision in input order."""
    if matrix_builder is None:
        from mysql_diagnostic_model_input import diagnostic_contracts, diagnostic_matrices

        contracts = diagnostic_contracts()

        def matrix_builder(inputs, encoder):
            return diagnostic_matrices(inputs, contracts, encoder)

    if set(bundles) != set(METHODS) or not raw_inputs or any(
        not isinstance(r, dict) or set(r) & REFERENCE_FIELDS
        for r in raw_inputs
    ):
        raise ValueError("Supply the three frozen bundles and unlabeled observation dictionaries")
    results = {}
    for method in METHODS:
        bundle = bundles[method]
        gate = matrix_builder(raw_inputs, bundle["gate_encoder"]).with_journal
        typer = matrix_builder(raw_inputs, bundle["type_encoder"]).with_journal
        if (gate.shape != (len(raw_inputs), bundle["gate"].n_features_in_)
                or typer.shape != (len(raw_inputs), bundle["typer"].n_features_in_)):
            raise ValueError(f"{method}: incompatible input matrix")
        scores = binary_scores(bundle["gate"], gate)
        classes = bundle["typer"].predict(typer)
        rows = decisions(scores, classes, bundle["threshold"])
        for row in rows:
            row["prediction"] = row.pop("predicted_class")
        results[method] = rows
    return results


def open_validation_parity(bundles, store=None):
    """Check all four outputs against the original published 1,200-row validation run."""
    from mysql_diagnostic_scores import classification_metrics
    from mysql_study_validation_features import validation_contracts, validation_matrices
    from register_mysql_study_training import PUBLIC_DOMAINS
    from register_mysql_study_validation import VERSION, load_validation

    store = store or Storage()
    report_path = OUT / "validation.json"
    report = json.loads(report_path.read_bytes())
    protocol = report["protocol"]
    prior = OUT / "validation_predictions.csv.gz"
    if (file_hash(prior) != report["predictions"] or protocol["freeze"] != file_hash(OUT / "freeze.json")
            or protocol["validation_release"] != VERSION
            or protocol["validation_specification"] != release_fingerprint(store, VERSION)
            or protocol["validation_adapter"] != source_hash("mysql_study_validation_features.py")):
        raise ValueError("Open validation artifacts differ from their published checksums")
    rows = load_validation(store)
    if len(rows) != 1200 or id_digest(rows) != protocol["validation_ids"]:
        raise ValueError("Unexpected validation membership")
    ids = [r["id"] for r in rows]
    catalog = validation_contracts()
    outputs = predict(bundles, [r["input"] for r in rows],
                      lambda inputs, enc: validation_matrices(inputs, catalog, enc))
    with gzip.open(prior, "rt", encoding="utf-8", newline="") as stream:
        saved = {(r["method"], r["id"]):r for r in csv.DictReader(stream)}
    context = [(i,r) for i,r in enumerate(rows) if r["input"]["application"].lower() not in PUBLIC_DOMAINS]
    if len(context) != 900 or any(r["target"] == "sqli" for _, r in context):
        raise ValueError("Unexpected contextual comparison cohort in open validation")
    context_results = {}
    for method in METHODS:
        for row_id, actual in zip(ids, outputs[method], strict=True):
            expected = saved[key(method, ARM), row_id]
            if (actual["gate_score"] != float(expected["gate_score"])
                    or actual["gate_prediction"] != int(expected["gate_prediction"])
                    or actual["type_if_flagged"] != expected["type_if_flagged"]
                    or actual["prediction"] != expected["prediction"]):
                raise ValueError(f"Original open validation responses differ for {method}")
        source_rows = [(r["target"], outputs[method][i]["prediction"], r["supported_tags"]) for i,r in context]
        result = classification_metrics(source_rows)
        context_results[method] = dict(rows=len(context), macro_f1=result["macro_f1"], fpr=result["fpr"],
                                       recall_by_class={label:v["recall"] for label,v in result["by_class"].items()})
    return dict(validation_release=VERSION, open_rows=len(ids), exact_outputs_per_model={k:len(v) for k,v in outputs.items()},
                context_900=context_results, report_sha256=file_hash(report_path),
                published_predictions_sha256=report["predictions"])
