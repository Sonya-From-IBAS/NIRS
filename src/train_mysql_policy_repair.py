"""Fit three policy-aware development challengers on train and compare on validation."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
from psycopg.types.json import Jsonb

from ml_models import new_classifier
from mysql_policy_features import policy_features
from mysql_superviz_registry import install_snapshot
from storage import ROOT, Storage, canonical, digest
import train_mysql_grouped as grouped


EXPERIMENT = "mysql-policy-development-v1"
OUT = ROOT / "results/mysql_policy_repair"
MODEL_NAMES = {name: "policy_development_v1_" + name for name in grouped.SETTINGS}


def portable_record(raw, base_view="sql_template_parameters"):
    observed = grouped.observed_record(raw)
    relations = policy_features(observed["input"])
    features = {**observed["features"], "context": relations}
    if base_view == "sql_template":
        features["parameters"] = {}
    elif base_view != "sql_template_parameters":
        raise ValueError(f"Unexpected frozen SQL baseline view {base_view!r}")
    return {"input": observed["input"], "features": features}


def fit_joint(train, method, baseline_config):
    """Fit independent encoders and classifiers using only the supplied training fold."""
    base_view = baseline_config["view"]
    rows = [portable_record(row, base_view) for row in train]
    attack_rows = [r for original, r in zip(train, rows, strict=True) if original["target"] != "legit"]
    attack_labels = [r["target"] for r in train if r["target"] != "legit"]
    if set(attack_labels) != set(grouped.LABELS) - {"legit"} or len(rows) == len(attack_rows):
        raise ValueError("Both gate classes and all four attack classes are required in training")
    text = baseline_config["tfidf"]
    gate_encoder, gate_x = grouped.encode(rows, "full_context", text)
    type_encoder, type_x = grouped.encode(attack_rows, "full_context", text)
    parameters = baseline_config["parameters"]
    gate = new_classifier(method, parameters).fit(gate_x, [int(r["target"] != "legit") for r in train])
    typer = new_classifier(method, parameters).fit(type_x, attack_labels)
    return dict(method=method, view="full_context", base_view=base_view, tfidf=text, parameters=parameters,
                threshold=baseline_config["threshold"], gate_encoder=gate_encoder, type_encoder=type_encoder,
                gate=gate, typer=typer)


def infer_joint(joint, rows):
    """Return scores and predicted classes from a joint estimator for unlabeled inputs."""
    return grouped.infer(joint, [portable_record(r, joint["base_view"]) for r in rows])


def comparable(relations):
    return relations.get("evidence.comparisons", 0) > 0 and not relations.get("evidence.uncompared_clauses", 0)


def infer_repaired(bundle, rows):
    """Use the frozen SQL model when a mandate is missing or only partly comparable."""
    rows = list(rows)
    prepared = [portable_record(r, bundle["joint"]["base_view"]) for r in rows]
    has_policy = [comparable(r["features"]["context"]) for r in prepared]
    policy_outputs = iter(grouped.infer(bundle["joint"], [r for r, keep in zip(prepared, has_policy) if keep]))
    sql_outputs = iter(grouped.infer(bundle["baseline"], [r for r, keep in zip(rows, has_policy) if not keep]))
    return [next(policy_outputs) if keep else next(sql_outputs) for keep in has_policy]


def score(predictions):
    overall = grouped.metrics(predictions)
    by_label = {}
    for label in grouped.LABELS:
        rows = [r for r in predictions if r["target"] == label]
        by_label[label] = sum(r["prediction"] in r["supported_tags"] for r in rows) / len(rows)
    return dict(overall, acceptable_recall=by_label)


def ids_digest(rows):
    return digest(canonical(sorted(r["id"] for r in rows)).encode())


def get_protocol(store):
    reference = grouped.existing_freeze(store, grouped.protocol(store))
    if not reference:
        raise ValueError("The baseline validation freeze is required")
    files = ("train_mysql_policy_repair.py", "mysql_policy_features.py", "mysql_corpus_features.py")
    hashes = {name: digest((ROOT/"src"/name).read_bytes().replace(b"\r\n", b"\n")) for name in files}
    protocol = dict(experiment=EXPERIMENT, release=grouped.VERSION,
                    baseline_freeze=digest(grouped.as_json(reference)), code=hashes,
                    baseline_protocol=reference["protocol"],
                    roles=["train", "validation"], status="development_validation",
                    fitting="one fixed model per family; original validation-selected hyperparameters and threshold",
                    inputs="same SQL view and masks as each frozen baseline plus portable policy relationships",
                    routing="joint for fully comparable observed mandates; missing/partial use the frozen SQL baseline")
    return protocol, reference


def existing_report(store, protocol):
    with store.connect() as conn:
        rows = conn.execute("""SELECT model_name, artifact_id, provenance FROM nirs.mysql_models
            WHERE release_id=%s AND model_name=ANY(%s)""", (grouped.VERSION, list(MODEL_NAMES.values()))).fetchall()
    if not rows:
        return None
    refs = {r["provenance"]["report"] for r in rows}
    if len(refs) != 1 or len(rows) != len(MODEL_NAMES):
        raise ValueError("Incomplete development experiment")
    report = json.loads(store.get_artifact(refs.pop()).read_bytes())
    registered = {r["model_name"]:r["artifact_id"] for r in rows}
    expected = {key:report["models"][name]["artifact"] for name,key in MODEL_NAMES.items()}
    if report["protocol"] != protocol or registered != expected:
        raise ValueError("Existing experiment has a different protocol or model artifacts")
    return report


def load_model(store, method):
    """Load a verified policy-aware challenger for unlabeled inference."""
    if method not in MODEL_NAMES:
        raise ValueError(f"Unknown classifier {method!r}")
    protocol, _ = get_protocol(store)
    report = existing_report(store, protocol)
    if report is None:
        raise ValueError("Fit the development experiment before loading a model")
    return joblib.load(store.get_artifact(report["models"][method]["artifact"]))


def calculate(store, tmp, protocol, frozen):
    train = grouped.read_role(store, "train")
    validation = grouped.read_role(store, "validation")
    grouped.check_disjoint(train, validation)
    if ids_digest(train) != frozen["training_ids_sha256"] or ids_digest(validation) != frozen["validation_ids_sha256"]:
        raise ValueError("Baseline and policy experiment memberships differ")
    models, predictions = {}, []
    for method, config in frozen["models"].items():
        baseline = joblib.load(store.get_artifact(config["artifact"]))
        joint = fit_joint(train, method, config)
        bundle = {"baseline": baseline, "joint": joint}
        path = tmp / (method + ".joblib")
        joblib.dump(bundle, path, compress=3)
        model_ref = store.register_artifact(path)
        restored = joblib.load(store.get_artifact(model_ref))
        old = grouped.predict(restored["baseline"], validation)
        if grouped.metrics(old) != config["validation"]:
            raise ValueError("Frozen baseline predictions do not reproduce the validation metrics")
        joint_outputs = infer_joint(restored["joint"], validation)
        joint_rows = grouped.attach_reference(validation, method, joint_outputs)
        repaired = grouped.attach_reference(validation, method, infer_repaired(restored, validation))
        predictions.extend(repaired)
        models[method] = dict(artifact=model_ref, baseline_artifact=config["artifact"],
                              baseline=score(old), joint_without_fallback=score(joint_rows),
                              validation=score(repaired))
    coverage = {}
    for role, records in (("train", train), ("validation", validation)):
        cover = sum(comparable(policy_features(r["input"])) for r in records)
        coverage[role] = dict(rows=len(records), comparable_policy=cover, sql_fallback=len(records)-cover)
    pred_ref = grouped.register(store, tmp, "validation_predictions.csv.gz", grouped.prediction_bytes(predictions))
    report = dict(protocol=protocol, models=models, coverage=coverage, predictions=pred_ref,
                  training_ids_sha256=ids_digest(train), validation_ids_sha256=ids_digest(validation))
    report_ref = grouped.register(store, tmp, "development.json", grouped.as_json(report))
    with store.write() as conn:
        for method, model in models.items():
            spec = dict(experiment=EXPERIMENT, role="validation", report=report_ref, predictions=pred_ref,
                        record_ids=report["validation_ids_sha256"], multiclass_column_in_artifact="prediction",
                        sql_prediction_column="binary_any_attack")
            model_name = MODEL_NAMES[method]
            conn.execute("""INSERT INTO nirs.mysql_models(release_id,model_name,artifact_id,input_mode,role,provenance)
                            VALUES (%s,%s,%s,'context','challenger',%s)""",
                         (grouped.VERSION, model_name, model["artifact"], Jsonb(spec)))
            check_id = "mysql_policy_" + digest(canonical([spec, method]).encode())
            conn.execute("""INSERT INTO nirs.mysql_checks(check_id,release_id,model_name,suite,metrics,specification)
                            VALUES (%s,%s,%s,%s,%s,%s)""",
                         (check_id, grouped.VERSION, model_name, EXPERIMENT, Jsonb(model["validation"]), Jsonb(spec)))
            Storage._copy(conn, "mysql_predictions", ["check_id","release_id","record_id","prediction","score"],
                          [(check_id, grouped.VERSION, r["id"], r["gate_prediction"], r["gate_score"])
                           for r in predictions if r["method"] == method])
    return report


def run(store, output=OUT):
    with store.connect() as guard, TemporaryDirectory() as tmp:
        guard.execute("SELECT pg_advisory_xact_lock(hashtextextended(%s,0))", (EXPERIMENT,))
        protocol, frozen = get_protocol(store)
        report = existing_report(store, protocol)
        if report is None:
            report = calculate(store, Path(tmp), protocol, frozen)
        output.mkdir(parents=True, exist_ok=True)
        install_snapshot(output/"development.json", grouped.as_json(report))
        install_snapshot(output/"validation_predictions.csv.gz", store.get_artifact(report["predictions"]).read_bytes())
    return report


if __name__ == "__main__":
    result = run(Storage())
    print({name: round(m["validation"]["macro_f1"], 4) for name,m in result["models"].items()})
