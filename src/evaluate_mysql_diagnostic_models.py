"""Freeze the integration on open data, then evaluate the admitted diagnostic cohort."""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from psycopg.types.json import Jsonb

from mysql_corpus_design import pack
from mysql_diagnostic_evaluation_data import admitted_releases, read_observations, read_scoring_events
from mysql_diagnostic_frozen import ARM, METHODS, load_models, open_validation_parity, predict
from mysql_diagnostic_model_input import diagnostic_contracts, diagnostic_matrices, open_probes
from mysql_diagnostic_scores import score_predictions
from mysql_reference_features import REFERENCE_FEATURE_NAMES
from mysql_study_model_input import study_matrices
from mysql_superviz_registry import install_snapshot
from storage import ROOT, Storage, canonical, digest, file_hash
from train_mysql_grouped import as_json
from train_mysql_reference_study import source_hash


SUITE = "mysql-diagnostic-ml-v1"
OUT = ROOT / "results/mysql_diagnostic_ml_v1"
SOURCES = ("evaluate_mysql_diagnostic_models.py", "mysql_diagnostic_evaluation_data.py",
           "mysql_diagnostic_frozen.py", "mysql_diagnostic_model_input.py", "mysql_diagnostic_scores.py",
           "mysql_study_validation_features.py", "mysql_reference_features.py", "evaluation_metrics.py")


def catalog_digest(catalog):
    rows = [dict(key=r.key, actor=r.actor_role, effect=r.effect, bindings=r.bindings, forms=r.templates,
                 card_schema=r.card_schema) for _,r in sorted(catalog.items())]
    return digest(canonical(rows).encode())


def activations(matrix):
    columns = matrix.reference_features
    counts = np.asarray((columns != 0).sum(axis=0)).ravel()
    return {k:int(v) for k,v in zip(REFERENCE_FEATURE_NAMES, counts, strict=True)}


def _available(raws):
    return dict(observations=len(raws), with_request=sum(isinstance(r.get("request"),dict) for r in raws),
                with_template=sum(bool(r.get("template")) for r in raws),
                with_provided_bindings=sum(r.get("parameter_origin")=="provided" for r in raws),
                with_review_display=sum(isinstance(r.get("presentation"),dict) for r in raws),
                with_component_message=sum(isinstance(r.get("service_log"),dict) for r in raws))


def open_probe_audit(bundles, catalog):
    probes = open_probes(catalog)
    raws = [p["input"] for p in probes]
    if {r["operation"] for r in raws} != {k[1] for k in catalog}:
        raise ValueError("Open checks must exercise every operation")
    models = {}
    for method, model in bundles.items():
        stages = {}
        for stage in ("gate", "type"):
            encoder = model[stage+"_encoder"]
            original = study_matrices(raws, {}, encoder)
            adapted = diagnostic_matrices(raws, catalog, encoder)
            if (original.with_journal[:, :-10] != adapted.with_journal[:, :-10]).nnz:
                raise ValueError("Integration changed the existing SQL, parameter or generic context prefix")
            cov = activations(adapted)
            if cov["reference.effect_report"] + cov["reference.effect_entitlement"] != len(raws):
                raise ValueError("A neutral known handler lost its observable effect")
            if any(cov[k] for k in REFERENCE_FEATURE_NAMES[2:]):
                raise ValueError("An open fixture gained an unobserved verdict or handler snapshot")
            stages[stage] = dict(columns=adapted.with_journal.shape[1], original=activations(original), adapted=cov)
        models[method] = stages
    return dict(inputs=_available(raws), distinct_forms=len({r["template"] for r in raws}), models=models,
                operations={op:_available([r for r in raws if r["operation"]==op]) for _,op,_ in sorted(catalog)})


def static_protocol(model_info, catalog):
    return dict(suite=SUITE, model_registry=model_info, releases=admitted_releases(), catalog_sha256=catalog_digest(catalog),
                code={f:source_hash(f) for f in SOURCES},
                primary="Strict macro-F1 over the four ground-truth classes. Five possible predictions.",
                threshold="Existing gate and type-stage artifacts. No model selection or fitting on the diagnostic cohort.",
                comparison="Same frozen full-journal models on the 900 contextual open validation rows. Different operations, class proportions and available authorization evidence.",
                slices="Per class, difficulty, operation, accessible input conflicts and supported labels. Inspect exact joint gate/type feature collisions and gate/type errors without further model changes.")


def preflight(store):
    bundles, metadata = load_models(store)
    catalog = diagnostic_contracts()
    report = dict(static=static_protocol(metadata,catalog), open_probes=open_probe_audit(bundles,catalog),
                  open_validation=open_validation_parity(bundles,store))
    OUT.mkdir(parents=True, exist_ok=True)
    install_snapshot(OUT / "protocol.json", as_json(report))
    return report


def _feature_keys(matrix):
    csr = matrix.tocsr(copy=True)
    csr.sum_duplicates()
    csr.eliminate_zeros()
    csr.sort_indices()
    result = []
    for start, stop in zip(csr.indptr[:-1], csr.indptr[1:], strict=True):
        indexes = np.asarray(csr.indices[start:stop], dtype="<i8").tobytes()
        values = np.asarray(csr.data[start:stop], dtype="<f8").tobytes()
        result.append(digest(len(indexes).to_bytes(4, "big") + indexes + values))
    return result


def predict_blind(bundles, observations, catalog):
    matrices, features = [], []
    def build(inputs, encoder):
        x = diagnostic_matrices(inputs, catalog, encoder)
        matrices.append(_feature_keys(x.with_journal))
        features.append(activations(x))
        return x
    outputs = predict(bundles, [r["input"] for r in observations], build)
    if len(matrices) != len(METHODS)*2:
        raise ValueError("Expected distinct gate and type transformations for each model")
    signatures, coverage = {}, {}
    for i, method in enumerate(METHODS):
        signatures[method] = list(zip(matrices[i*2], matrices[i*2+1], strict=True))
        coverage[method] = dict(gate=features[i*2], typer=features[i*2+1])
    return outputs, signatures, coverage


def representation_summary(events, signatures, predictions):
    votes, decisions = defaultdict(Counter), {}
    breakdown = {}
    for e,signature,p in zip(events,signatures,predictions,strict=True):
        truth = e["target"]
        votes[signature][truth] += 1
        if decisions.setdefault(signature, p["prediction"]) != p["prediction"]:
            raise ValueError("Identical model inputs must produce identical labels")
        counters = breakdown.setdefault(truth,dict(rows=0, gate_attack=0, type_correct_if_evaluated=0, final_correct=0))
        counters["rows"] += 1
        counters["gate_attack"] += p["gate_prediction"]
        counters["type_correct_if_evaluated"] += p["type_if_flagged"] == truth
        counters["final_correct"] += p["prediction"] == truth
    mixed = [c for c in votes.values() if len(c)>1]
    ceiling = sum(max(c.values()) for c in votes.values())
    return dict(distinct_joint_vectors=len(votes), conflicting_joint_vectors=len(mixed),
                rows_in_conflicting_vectors=sum(sum(c.values()) for c in mixed),
                strict_correct_ceiling=ceiling, strict_accuracy_ceiling=ceiling/len(events), stages_by_class=breakdown)


def sealed_predictions(store, protocol_sha, observations, outputs):
    records = [dict(id=r["id"], release=r["release"], method=m, **p) for m in METHODS
               for r,p in zip(observations,outputs[m],strict=True)]
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "blind_predictions.jsonl.gz"
        path.write_bytes(pack(records))
        asset = store.register_artifact(path)
    seal = dict(protocol_sha256=protocol_sha, rows=len(observations), predictions=len(records),
                models=list(METHODS), predictions_artifact=asset)
    install_snapshot(OUT / "prediction_seal.json", as_json(seal))
    return seal


def save_checks(store, report, observations, outputs):
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "evaluation.json"
        path.write_bytes(as_json(report))
        asset = store.register_artifact(path)
        with store.write() as conn:
            conn.execute("SELECT pg_advisory_xact_lock(hashtextextended(%s,0))",(SUITE,))
            for m in METHODS:
                name = report["registry"]["models"][m]["model_name"]
                check_id = SUITE + "/" + m
                spec = dict(report=asset, suite=SUITE, predictions=report["prediction_seal"]["predictions_artifact"],
                            protocol=report["prediction_seal"]["protocol_sha256"],
                            sql_prediction_column="binary_any_attack", multiclass_column_in_artifact="prediction")
                metrics = report["models"][m]["overall"]
                expected = [(r["release"],r["id"],p["gate_prediction"],p["gate_score"])
                            for r,p in zip(observations,outputs[m],strict=True)]
                previous = conn.execute("SELECT release_id,model_name,metrics,specification FROM nirs.mysql_checks WHERE check_id=%s",
                                        (check_id,)).fetchone()
                if previous is None:
                    conn.execute("""INSERT INTO nirs.mysql_checks(check_id,release_id,model_name,suite,metrics,specification)
                                 VALUES (%s,%s,%s,%s,%s,%s)""",
                                 (check_id, report["registry"]["train_release"], name, SUITE, Jsonb(metrics), Jsonb(spec)))
                    Storage._copy(conn,"mysql_predictions",["check_id","release_id","record_id","prediction","score"],
                                  [(check_id,*r) for r in expected])
                elif previous != dict(release_id=report["registry"]["train_release"], model_name=name,
                                       metrics=metrics, specification=spec):
                    raise ValueError("Existing check differs from this frozen evaluation")
                actual = conn.execute("""SELECT release_id,record_id,prediction,score FROM nirs.mysql_predictions
                                         WHERE check_id=%s""",(check_id,)).fetchall()
                if sorted((r["release_id"],r["record_id"],r["prediction"],r["score"]) for r in actual) != sorted(expected):
                    raise ValueError("Stored predictions differ from the blind inference output")
    install_snapshot(OUT / "evaluation.json", as_json(report))


def evaluate(store):
    plan_path = OUT / "protocol.json"
    plan = json.loads(plan_path.read_bytes())
    bundles, metadata = load_models(store)
    catalog = diagnostic_contracts()
    if static_protocol(metadata,catalog) != plan["static"]:
        raise ValueError("Evaluation inputs or implementation changed since open preflight")
    releases = plan["static"]["releases"]
    obs = read_observations(store, releases)
    outputs, signatures, coverage = predict_blind(bundles, obs, catalog)
    seal = sealed_predictions(store, file_hash(plan_path), obs, outputs)
    events = read_scoring_events(store, releases, obs)
    models, matrix_analysis = {}, {}
    for m in METHODS:
        pred = {r["id"]:p["prediction"] for r,p in zip(obs,outputs[m],strict=True)}
        models[m] = score_predictions(events, pred)
        matrix_analysis[m] = representation_summary(events, signatures[m], outputs[m])
    report = dict(suite=SUITE, registry=metadata, prediction_seal=seal, models=models,
                  observed_fields=_available([r["input"] for r in obs]), feature_activations=coverage,
                  matrix_analysis=matrix_analysis, open_context_comparison=plan["open_validation"]["context_900"])
    save_checks(store, report, obs, outputs)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("preflight","evaluate"))
    phase = parser.parse_args().phase
    if phase == "preflight":
        result = preflight(Storage())
        print("Open preflight sealed:", result["open_probes"]["inputs"]["observations"], "probes")
    else:
        outcome = evaluate(Storage())
        print("Scored", outcome["prediction_seal"]["predictions"], "predictions")
