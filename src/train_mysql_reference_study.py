"""Fit the six paired study classifiers on train, freeze them, then evaluate on validation."""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import scipy
import sklearn
from psycopg.types.json import Jsonb

from check_mysql_study_training_inputs import identical_feature_groups
from ml_models import SEED, binary_scores, new_classifier
from mysql_reference_features import REFERENCE_FEATURE_NAMES
from mysql_study_model_input import fit_study_encoder, study_matrices
from mysql_study_training_features import training_contracts
from mysql_superviz_registry import install_snapshot
from register_mysql_study_training import PUBLIC_DOMAINS, VERSION as TRAIN, load_training
from storage import ROOT, Storage, canonical, digest
import train_mysql_grouped as grouped


EXPERIMENT = "mysql-reference-ablation-v1"
OUT = ROOT / "results/mysql_reference_study_v1"
ARMS = ("without_journal", "with_journal")
METHODS = ("LogisticRegression", "LinearSVC", "RandomForest")


def key(method, arm):
    return f"{EXPERIMENT}/{method}/{arm}"


def id_digest(rows):
    return digest(canonical(sorted(r["id"] for r in rows)).encode())


def cohort(rows, role, n):
    expected = {"legit": 4 * n, **{c: n for c in grouped.LABELS if c != "legit"}}
    if Counter(r["target"] for r in rows) != expected or len({r["id"] for r in rows}) != len(rows):
        raise ValueError(f"Unexpected {role} membership or class counts")
    if any(r["study_reference"]["role"] != role or r["target"] not in r["supported_tags"] for r in rows):
        raise ValueError(f"Invalid {role} role or supported tag")


def source_hash(name):
    return digest((ROOT / "src" / name).read_bytes().replace(b"\r\n", b"\n"))


def settings():
    # Carry over previously frozen estimator settings. Both arms share the new
    # protocol's full SQL/template/parameter view and the four common policy facts.
    path = ROOT / "results/mysql_grouped_ml/freeze.json"
    previous = json.loads(path.read_bytes())
    return {m: {k: previous["models"][m][k] for k in ("parameters", "threshold")} for m in METHODS}


def release_fingerprint(store, version):
    with store.connect() as conn:
        row = conn.execute("SELECT specification FROM nirs.mysql_releases WHERE release_id=%s", (version,)).fetchone()
    if row is None:
        raise ValueError(f"Missing study release {version}")
    return digest(canonical(row["specification"]).encode())


def fit_stage_inputs(train):
    raw = [r["input"] for r in train]
    attack_rows = [r for r in train if r["target"] != "legit"]
    attacks = [r["input"] for r in attack_rows]
    catalog = training_contracts()
    gate_encoder = fit_study_encoder(raw)
    type_encoder = fit_study_encoder(attacks)
    return (gate_encoder, type_encoder, study_matrices(raw, catalog, gate_encoder),
            study_matrices(attacks, catalog, type_encoder))


def fit_pair(method, spec, train, stages):
    gate_encoder, type_encoder, gate_x, type_x = stages
    truth = [int(r["target"] != "legit") for r in train]
    attack_labels = [r["target"] for r in train if r["target"] != "legit"]
    models = {}
    for arm in ARMS:
        matrix_gate, matrix_type = getattr(gate_x, arm), getattr(type_x, arm)
        models[arm] = dict(method=method, arm=arm, threshold=spec["threshold"],
                           gate_encoder=gate_encoder, type_encoder=type_encoder,
                           gate=new_classifier(method, spec["parameters"]).fit(matrix_gate, truth),
                           typer=new_classifier(method, spec["parameters"]).fit(matrix_type, attack_labels))
    return models


def freeze_models(store, tmp, train):
    configs = settings()
    protocol = dict(experiment=EXPERIMENT, train_release=TRAIN, train_specification=release_fingerprint(store, TRAIN),
                    train_ids=id_digest(train), training_groups=sorted({r["group"] for r in train}),
                    typer_train_ids=id_digest([r for r in train if r["target"] != "legit"]),
                    gate_rows=len(train), typer_rows=sum(r["target"] != "legit" for r in train),
                    configuration=configs, seed=SEED, sql_view="sql_template_parameters", tfidf=True,
                    threshold_source="mysql-superviz-grouped-v3 previously frozen development choices",
                    journal_columns=list(REFERENCE_FEATURE_NAMES[4:]), sklearn=sklearn.__version__,
                    scipy=scipy.__version__, numpy=np.__version__,
                    code={f:source_hash(f) for f in ("train_mysql_reference_study.py","mysql_study_model_input.py",
                          "mysql_study_training_features.py","train_mysql_grouped.py","train_mysql_policy_repair.py",
                          "mysql_policy_features.py","mysql_prepared_features.py","ml_models.py","sql_views.py")})
    names = [key(m,a) for m in METHODS for a in ARMS]
    with store.connect() as conn:
        prior = conn.execute("""SELECT model_name,artifact_id,provenance FROM nirs.mysql_models
            WHERE release_id=%s AND model_name=ANY(%s)""", (TRAIN,names)).fetchall()
    if prior:
        refs = {r["provenance"]["freeze"] for r in prior}
        if len(prior) != len(names) or len(refs) != 1:
            raise ValueError("Incomplete paired model registration")
        frozen = json.loads(store.get_artifact(refs.pop()).read_bytes())
        recorded = {key(m,a): artifact for m,arms in frozen["models"].items() for a,artifact in arms.items()}
        if frozen["protocol"] != protocol or recorded != {r["model_name"]:r["artifact_id"] for r in prior}:
            raise ValueError("Frozen experiment differs from the current configuration or training cohort")
        return frozen
    stages = fit_stage_inputs(train)
    models = {}
    for method in METHODS:
        models[method] = {}
        for arm,bundle in fit_pair(method,configs[method],train,stages).items():
            path = tmp / f"{method}-{arm}.joblib"
            joblib.dump(bundle,path,compress=3)
            models[method][arm] = store.register_artifact(path)
    frozen = dict(protocol=protocol,models=models)
    freeze_ref = grouped.register(store,tmp,"freeze.json",grouped.as_json(frozen))
    with store.write() as conn:
        for method in METHODS:
            for arm,asset in models[method].items():
                conn.execute("""INSERT INTO nirs.mysql_models
                    (release_id,model_name,artifact_id,input_mode,role,provenance)
                    VALUES (%s,%s,%s,'context','challenger',%s)""",
                    (TRAIN,key(method,arm),asset,Jsonb(dict(experiment=EXPERIMENT, freeze=freeze_ref, arm=arm))))
    return frozen


def issue_predictions(bundle, rows, gate_inputs, type_inputs):
    arm = bundle["arm"]
    scores = binary_scores(bundle["gate"], getattr(gate_inputs, arm))
    labels = bundle["typer"].predict(getattr(type_inputs, arm))
    return grouped.predictions(rows,key(bundle["method"],arm),scores,labels,bundle["threshold"])


def slice_counts(rows):
    """Keep denominators visible also for slices containing no examples of a class."""
    truth = Counter(r["target"] for r in rows)
    count = len(rows)
    strict = sum(r["prediction"] == r["target"] for r in rows)
    acceptable = sum(r["prediction"] in r["supported_tags"] for r in rows)
    benign = truth["legit"]
    fp = sum(r["target"] == "legit" and r["prediction"] != "legit" for r in rows)
    wrong_mask = sum(r["target"] in ("privilege", "exfiltration") and r["prediction"] == "obfuscated" for r in rows)
    return dict(rows=count, strict_correct=strict, acceptable_correct=acceptable, benign=benign,
                false_alarms=fp, fpr=fp/benign if benign else None, basic_attack_as_obfuscated=wrong_mask,
                per_class={c:dict(support=n, strict=sum(r["target"] == c and r["prediction"] == c for r in rows),
                           acceptable=sum(r["target"] == c and r["prediction"] in r["supported_tags"] for r in rows))
                           for c,n in sorted(truth.items())})


def summarize(pred, validation):
    slices = defaultdict(lambda: defaultdict(list))
    for r,original in zip(pred,validation,strict=True):
        if r["id"] != original["id"]:
            raise ValueError("Prediction metadata are out of order")
        ref = original["study_reference"]
        application = original["input"]["application"]
        source = "superviz26" if application.lower() in PUBLIC_DOMAINS else "context"
        features = original["study_features"]
        visible = ("stage_known" if features["reference.stage_known"] else
                   "representation_only" if features["reference.representation_known"] else "unknown")
        for name,value in (("source",source),("application",application),("availability",ref["availability"]),
                           ("source_and_availability",source + "/" + ref["availability"]),("observable",visible)):
            slices[name][value].append(r)
        if source == "context":
            for field in ("underlying_effect","difficulty","cause"):
                slices[field][ref[field]].append(r)
            if ref["cause"] == "technical_fault":
                slices["technical_fault_access"]["allowed" if r["target"] == "legit" else "denied"].append(r)
            if ref.get("witness_group") and r["target"] != "legit":
                slices["planned_witness_groups"][str(ref["witness_group"])].append(r)
    return dict(overall=grouped.metrics(pred), counts=slice_counts(pred),
                slices={k:{value:slice_counts(records) for value,records in sorted(groups.items())}
                        for k,groups in sorted(slices.items())})


def paired_changes(baseline, extended):
    changes = Counter()
    for a,b in zip(baseline,extended,strict=True):
        if a["id"] != b["id"] or a["target"] != b["target"]:
            raise ValueError("Paired comparisons require aligned IDs and targets")
        changes["different_final_predictions"] += a["prediction"] != b["prediction"]
        for score, correct in (("strict", [p["prediction"] == p["target"] for p in (a,b)]),
                               ("acceptable", [p["prediction"] in p["supported_tags"] for p in (a,b)])):
            changes[score+"_improved"] += not correct[0] and correct[1]
            changes[score+"_regressed"] += correct[0] and not correct[1]
    return dict(changes)


def policy_control(rows):
    known = [r for r in rows if r["study_features"]["reference.mandate_known"]]
    votes = []
    for row in known:
        facts = row["study_features"]
        if facts["reference.effect_report"] + facts["reference.effect_entitlement"] != 1:
            raise ValueError("Verified policy needs exactly one operation effect")
        cls = "exfiltration" if facts["reference.effect_report"] else "privilege"
        votes.append(dict(target=row["target"], supported_tags=row["supported_tags"],
                          prediction=cls if facts["reference.outside_mandate"] else "legit"))
    return dict(covered=len(known), uncovered=len(rows)-len(known), covered_results=slice_counts(votes),
                uncovered_by_class=dict(Counter(r["target"] for r in rows if not r["study_features"]["reference.mandate_known"])))


def evaluate(store, tmp, train, frozen):
    from mysql_study_validation_features import validation_contracts, validation_matrices
    from register_mysql_study_validation import VERSION as VAL, load_validation

    validation = load_validation(store)
    cohort(validation, "validation", 150)
    grouped.check_disjoint(train,validation)
    freeze_ref = digest(grouped.as_json(frozen))
    spec = dict(experiment=EXPERIMENT,validation_release=VAL,validation_specification=release_fingerprint(store,VAL),
                validation_ids=id_digest(validation),groups=sorted({r["group"] for r in validation}),freeze=freeze_ref,
                validation_adapter=source_hash("mysql_study_validation_features.py"),
                collision_audit=source_hash("check_mysql_study_training_inputs.py"))
    with store.connect() as conn:
        prior = conn.execute("""SELECT model_name,specification FROM nirs.mysql_checks
            WHERE release_id=%s AND suite=%s""", (TRAIN,EXPERIMENT)).fetchall()
    if prior:
        refs = {r["specification"]["report"] for r in prior}
        if {r["model_name"] for r in prior} != {key(m,a) for m in METHODS for a in ARMS} or len(prior) != 6 or len(refs) != 1:
            raise ValueError("Incomplete paired validation registration")
        report = json.loads(store.get_artifact(refs.pop()).read_bytes())
        if report["protocol"] != spec:
            raise ValueError("Validation protocol differs from its stored evaluation")
        return report

    catalog = validation_contracts()
    raw = [r["input"] for r in validation]
    expected = np.asarray([[r["study_features"][k] for k in REFERENCE_FEATURE_NAMES] for r in validation])
    attack_mask = np.asarray([r["target"] != "legit" for r in validation])
    attack_rows = [r for r in validation if r["target"] != "legit"]
    predictions, models, paired = [], {}, {}
    for method in METHODS:
        models[method], arm_pred = {}, {}
        for arm in ARMS:
            bundle = joblib.load(store.get_artifact(frozen["models"][method][arm]))
            if bundle["method"] != method or bundle["arm"] != arm:
                raise ValueError("Registered artifact belongs to another classifier")
            gate_x = validation_matrices(raw,catalog,bundle["gate_encoder"])
            type_x = validation_matrices(raw,catalog,bundle["type_encoder"])
            for matrices in (gate_x,type_x):
                if ((matrices.with_journal[:, :-6] != matrices.without_journal).nnz or
                        not np.array_equal(matrices.reference_features.toarray(), expected)):
                    raise ValueError("Journal ablation or stored validation evidence does not reproduce")
            records = issue_predictions(bundle,validation,gate_x,type_x)
            models[method][arm] = summarize(records,validation)
            models[method][arm]["type_input_collisions_on_true_attacks"] = identical_feature_groups(
                getattr(type_x,arm)[attack_mask], attack_rows)
            predictions.extend(records)
            arm_pred[arm] = records
        paired[method] = paired_changes(arm_pred[ARMS[0]],arm_pred[ARMS[1]])
    pred_ref = grouped.register(store,tmp,"validation_predictions.csv.gz",grouped.prediction_bytes(predictions))
    report = dict(protocol=spec,models=models,paired_changes=paired,mandate_control=policy_control(validation),
                  predictions=pred_ref)
    report_ref = grouped.register(store,tmp,"validation.json",grouped.as_json(report))
    with store.write() as conn:
        for method in METHODS:
            for arm in ARMS:
                name = key(method,arm)
                check_id = "refval_" + digest(canonical([spec,name]).encode())
                conn.execute("""INSERT INTO nirs.mysql_checks(check_id,release_id,model_name,suite,metrics,specification)
                    VALUES (%s,%s,%s,%s,%s,%s)""", (check_id,TRAIN,name,EXPERIMENT,
                    Jsonb(models[method][arm]["overall"]),Jsonb(dict(spec,report=report_ref,predictions=pred_ref))))
                Storage._copy(conn,"mysql_predictions",["check_id","release_id","record_id","prediction","score"],
                              [(check_id,VAL,r["id"],r["gate_prediction"],r["gate_score"]) for r in predictions
                               if r["method"] == name])
    return report


def run(store, phase="all", output=OUT):
    with store.connect() as guard, TemporaryDirectory() as tmp:
        guard.execute("SELECT pg_advisory_xact_lock(hashtextextended(%s,0))",(EXPERIMENT,))
        train = load_training(store)
        cohort(train,"train",700)
        frozen = freeze_models(store,Path(tmp),train)
        output.mkdir(exist_ok=True,parents=True)
        install_snapshot(output/"freeze.json",grouped.as_json(frozen))
        if phase == "fit":
            return frozen
        report = evaluate(store,Path(tmp),train,frozen)
        install_snapshot(output/"validation.json",grouped.as_json(report))
        install_snapshot(output/"validation_predictions.csv.gz",store.get_artifact(report["predictions"]).read_bytes())
        return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("all","fit"), default="all")
    result = run(Storage(),parser.parse_args().phase)
    if "predictions" in result:
        print({m:{a:round(v["overall"]["macro_f1"],4) for a,v in arms.items()} for m,arms in result["models"].items()})
    else:
        print("Frozen:", sorted(result["models"]))
