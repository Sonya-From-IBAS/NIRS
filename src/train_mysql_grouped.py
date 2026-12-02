"""Fit, freeze and evaluate three two-stage classifiers on the grouped MySQL release."""
import argparse
import csv
import gzip
import io
import json
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import scipy
import sklearn
from psycopg.types.json import Jsonb
from scipy.sparse import hstack
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import confusion_matrix
from sklearn.preprocessing import MaxAbsScaler

from ml_models import SEED, binary_scores, new_classifier
from mysql_prepared_features import model_features, prepare_observation
from mysql_superviz_registry import install_snapshot
from prepare_mysql_joint_split import LABELS, load_partition
from sql_views import Symbols, Token, masked_tokens
from storage import ROOT, Storage, canonical, digest
from superviz_observed_parameters import PLACEHOLDER, SQL_TOKENS, TEMPLATE_TOKENS


VERSION = "mysql-superviz-grouped-v3"
OUT = ROOT / "results/mysql_grouped_ml"
VIEWS = (("sql_template", True), ("sql_template_parameters", True),
         ("full_context", True), ("full_context", False))
SETTINGS = {
    "LogisticRegression": [{"C": 0.2}, {"C": 1.0}],
    "LinearSVC": [{"C": 0.2}, {"C": 1.0}],
    "RandomForest": [{"n_estimators": 128, "max_depth": 12, "min_samples_leaf": 4},
                     {"n_estimators": 128, "max_depth": 24, "min_samples_leaf": 2}],
}
THRESHOLDS = {name: ([0.5, 0.4, 0.6] if name == "RandomForest" else [0.0, -0.3, 0.3])
              for name in SETTINGS}
NAMES = {name: "two_stage_" + name for name in SETTINGS}
PREDICTION_FIELDS = ("method", "id", "group", "target", "supported_tags", "gate_score",
                     "gate_prediction", "type_if_flagged", "prediction")


@lru_cache(maxsize=16384)
def masked_text(sql, template=False):
    if template:
        parts = []
        for token in TEMPLATE_TOKENS.finditer(sql):
            part = token.group()
            if token.lastgroup == "slot":
                part = "?"
            elif token.lastgroup in ("string", "double_string"):
                part = PLACEHOLDER.sub("?", part)
            parts.append(part)
        sql = "".join(parts)
    tokens = [Token("string" if t.lastgroup=="double_string" else t.lastgroup, t.group(), t.start(), t.end())
              for t in SQL_TOKENS.finditer(sql)]
    return " ".join(masked_tokens(tokens, Symbols()))


def documents(rows):
    for row in rows:
        item = row["input"]
        tokens = masked_text(item["sql"]).split()
        template = masked_text(item["template"], True).split()
        yield " ".join([*("S:" + t for t in tokens), *("T:" + t for t in template)])


def encode(rows, view, text, fitted=None):
    values = [model_features(r, view) for r in rows]
    if fitted is None:
        vector = DictVectorizer()
        scale = MaxAbsScaler()
        numeric = scale.fit_transform(vector.fit_transform(values))
        tfidf = None
        if text:
            tfidf = TfidfVectorizer(tokenizer=str.split, token_pattern=None, lowercase=False,
                                    ngram_range=(1, 2), min_df=2, max_features=4000, sublinear_tf=True)
            words = tfidf.fit_transform(documents(rows))
        fitted = {"vector": vector, "scale": scale, "tfidf": tfidf}
    else:
        numeric = fitted["scale"].transform(fitted["vector"].transform(values))
        if text:
            words = fitted["tfidf"].transform(documents(rows))
    return fitted, hstack((numeric, words), format="csr") if text else numeric.tocsr()


def decisions(scores, types, threshold):
    return [dict(gate_score=float(score), gate_prediction=int(score >= threshold), type_if_flagged=str(attack),
                 predicted_class=str(attack) if score >= threshold else "legit")
            for score, attack in zip(scores, types, strict=True)]


def attach_reference(rows, method, outputs):
    return [dict(method=method, id=r["id"], group=r["group"], target=r["target"],
                 supported_tags=r["supported_tags"], gate_score=d["gate_score"], gate_prediction=d["gate_prediction"],
                 type_if_flagged=d["type_if_flagged"], prediction=d["predicted_class"])
            for r, d in zip(rows, outputs, strict=True)]


def predictions(rows, method, scores, types, threshold):
    return attach_reference(rows, method, decisions(scores,types,threshold))


def metrics(records):
    truth = [r["target"] for r in records]
    pred = [r["prediction"] for r in records]
    cm = confusion_matrix(truth, pred, labels=LABELS)
    total = int(cm.sum())
    if not total or (cm.sum(axis=1) == 0).any():
        raise ValueError("Five-class scoring requires support for every class")
    classes = {}
    for i, label in enumerate(LABELS):
        support = int(cm[i].sum())
        tp, fp, fn = int(cm[i,i]), int(cm[:,i].sum()-cm[i,i]), support-int(cm[i,i])
        classes[label] = dict(support=support, precision=tp/(tp+fp) if tp+fp else 0.0,
                              recall=tp/support, f1=2*tp/(2*tp+fp+fn), fpr=fp/(total-support))
        if label != "legit":
            events = [r for r in records if r["target"] == label]
            classes[label]["gate_recall"] = sum(r["gate_prediction"] for r in events)/support
            classes[label]["type_recall_given_true_attack"] = sum(r["type_if_flagged"] == label for r in events)/support
    benign = LABELS.index("legit")
    n_benign = classes["legit"]["support"]
    attacks = [r for r in records if r["target"] != "legit"]
    tp_gate = sum(r["gate_prediction"] for r in attacks)
    fp_gate = int(n_benign - cm[benign,benign])
    return dict(rows=total, labels=list(LABELS), confusion=cm.tolist(), per_class=classes,
                macro_f1=sum(r["f1"] for r in classes.values())/len(classes),
                accuracy=float(cm.trace()/total),
                acceptable_accuracy=sum(r["prediction"] in r["supported_tags"] for r in records)/total,
                min_attack_recall=min(classes[k]["recall"] for k in LABELS if k!="legit"),
                gate=dict(recall=tp_gate/len(attacks), fpr=fp_gate/n_benign,
                          f1=2*tp_gate/(len(attacks)+tp_gate+fp_gate), missed=len(attacks)-tp_gate,
                          false_alarms=fp_gate, attack_support=len(attacks), benign_support=n_benign),
                type_accuracy_given_true_attack=sum(r["type_if_flagged"]==r["target"] for r in attacks)/len(attacks))


def read_role(store, role):
    rows = list(load_partition(role, store, version=VERSION))
    if (len(rows)!=len({r["id"] for r in rows}) or {r["target"] for r in rows}!=set(LABELS)
            or any(r["target"] not in r["supported_tags"] for r in rows)):
        raise ValueError(f"Unusable class evidence in {role}")
    return rows


def check_disjoint(left, right):
    for field in ("id", "group"):
        if {r[field] for r in left} & {r[field] for r in right}:
            raise ValueError(f"Partitions overlap on {field}")


def candidate_rank(result):
    return result["macro_f1"], result["min_attack_recall"], -result["gate"]["fpr"]


def observed_record(record):
    data = record.get("input", record)
    if "features" in record:
        return {"input": data, "features": record["features"]}
    values, contract = data.get("values"), data.get("parameter_contract")
    if data.get("parameter_supplied") is False:
        values = None
    if values is None and isinstance(contract, list):
        contract = {slot["name"]: slot.get("type") for slot in contract}
    prepared = prepare_observation(dict(sql_text=data["sql"], template_sql=data["template"],
                                        parameters=values, parameter_types=contract,
                                        parameter_origin=data.get("parameter_origin"), context=data))
    return {"input": data, "features": prepared["features"]}


def infer(bundle, rows):
    """Classify raw observation mappings with SQL, template and optional bindings/context.

    An already prepared input/features pair is also supported. Each output
    includes the end-to-end label and the conditional attack type diagnostic.
    """
    rows = [observed_record(row) for row in rows]
    if not rows:
        return []
    view, text = bundle["view"], bundle["tfidf"]
    _, gate_x = encode(rows, view, text, bundle["gate_encoder"])
    _, type_x = encode(rows, view, text, bundle["type_encoder"])
    scores = binary_scores(bundle["gate"], gate_x)
    types = bundle["typer"].predict(type_x)
    return decisions(scores, types, bundle["threshold"])


def predict(bundle, rows):
    return attach_reference(rows, bundle["method"], infer(bundle,rows))


def choose_models(train, validation):
    attacks = [r for r in train if r["target"]!="legit"]
    best, scores, grid = {}, {}, {name:[] for name in SETTINGS}
    for view, text in VIEWS:
        gate_encoder, train_x = encode(train, view, text)
        type_encoder, attack_x = encode(attacks, view, text)
        _, val_gate = encode(validation, view, text, gate_encoder)
        _, val_type = encode(validation, view, text, type_encoder)
        for name, configs in SETTINGS.items():
            for setting in configs:
                params = dict(setting, class_weight="balanced")
                gate = new_classifier(name, params).fit(train_x, [int(r["target"]!="legit") for r in train])
                typer = new_classifier(name, params).fit(attack_x, [r["target"] for r in attacks])
                raw, types = binary_scores(gate, val_gate), typer.predict(val_type)
                for threshold in THRESHOLDS[name]:
                    result = metrics(predictions(validation, name, raw, types, threshold))
                    spec = dict(method=name, view=view, tfidf=text, parameters=params, threshold=threshold)
                    grid[name].append(dict(**spec, macro_f1=result["macro_f1"],
                                           min_attack_recall=result["min_attack_recall"], fpr=result["gate"]["fpr"]))
                    rank = candidate_rank(result)
                    if name not in scores or rank > scores[name]:
                        scores[name] = rank
                        best[name] = dict(**spec, gate_encoder=gate_encoder, type_encoder=type_encoder,
                                          gate=gate, typer=typer)
    return best, grid


def prediction_bytes(rows):
    data = io.BytesIO()
    with gzip.GzipFile(filename="", fileobj=data, mode="wb", mtime=0) as compressed:
        with io.TextIOWrapper(compressed, encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=PREDICTION_FIELDS, lineterminator="\n")
            writer.writeheader()
            for row in rows:
                writer.writerow(dict(row, supported_tags=canonical(row["supported_tags"])))
    return data.getvalue()


def as_json(value):
    return (json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True)+"\n").encode()


def register(store, directory, filename, data):
    path = directory/filename
    path.write_bytes(data)
    return store.register_artifact(path)


def protocol(store):
    with store.connect() as c:
        release = c.execute("SELECT specification FROM nirs.mysql_releases WHERE release_id=%s", (VERSION,)).fetchone()
    if not release:
        raise ValueError(f"Missing frozen dataset {VERSION}")
    filenames = ("train_mysql_grouped.py", "ml_models.py", "mysql_prepared_features.py", "sql_views.py",
                 "superviz_observed_parameters.py")
    code = {name: digest((ROOT/"src"/name).read_bytes().replace(b"\r\n", b"\n")) for name in filenames}
    snapshot = release["specification"]
    return dict(release=VERSION, membership_artifact=snapshot["membership_artifact"],
                prepared_sha256=snapshot["audit"]["bindings"]["prepared_sha256"],
                code=code, sklearn=sklearn.__version__, scipy=scipy.__version__, numpy=np.__version__, seed=SEED, classes=list(LABELS),
                candidates=SETTINGS, thresholds=THRESHOLDS, views=[list(v) for v in VIEWS],
                stages=["any_attack", "type_given_attack"], training="fresh; gate on train; typer on training attacks",
                selection=["validation_macro_f1", "minimum_attack_class_recall", "lower_gate_fpr", "first_grid_entry"],
                threshold_score={"LogisticRegression":"decision_function", "LinearSVC":"decision_function",
                                 "RandomForest":"attack_probability"})


def existing_freeze(store, spec):
    with store.connect() as c:
        models = c.execute("""SELECT model_name,artifact_id,provenance FROM nirs.mysql_models
                           WHERE release_id=%s AND model_name=ANY(%s)""", (VERSION,list(NAMES.values()))).fetchall()
    if not models:
        return None
    refs = {r["provenance"]["freeze"] for r in models}
    if len(refs)!=1 or len(models)!=len(NAMES):
        raise ValueError("Incomplete model freeze")
    result = json.loads(store.get_artifact(refs.pop()).read_bytes())
    if result["protocol"]!=spec or any(result["models"][k]["artifact"]!=r["artifact_id"]
           for k in NAMES for r in models if r["model_name"]==NAMES[k]):
        raise ValueError("Registered protocol or models have changed; choose a new experiment")
    return result


def freeze_models(store, directory, spec):
    train, val = read_role(store,"train"), read_role(store,"validation")
    check_disjoint(train,val)
    best, grid = choose_models(train,val)
    models, validation_predictions = {}, []
    for method, bundle in best.items():
        path = directory/(method+".joblib")
        joblib.dump(bundle,path,compress=3)
        asset = store.register_artifact(path)
        checked = joblib.load(store.get_artifact(asset))
        val_pred = predict(checked,val)
        validation_predictions.extend(val_pred)
        models[method] = dict(artifact=asset, view=bundle["view"], tfidf=bundle["tfidf"],
            parameters=bundle["parameters"], threshold=bundle["threshold"], validation=metrics(val_pred),
            training=metrics(predict(checked,train)))
    primary = max(models, key=lambda name:candidate_rank(models[name]["validation"]))
    result = dict(protocol=spec, primary_validation_choice=primary, models=models, validation_candidates=grid,
                  validation_predictions=register(store,directory,"validation.csv.gz",prediction_bytes(validation_predictions)),
                  training_groups=sorted({r["group"] for r in train}), validation_groups=sorted({r["group"] for r in val}),
                  training_ids_sha256=digest(canonical(sorted(r["id"] for r in train)).encode()),
                  validation_ids_sha256=digest(canonical(sorted(r["id"] for r in val)).encode()))
    freeze_ref = register(store,directory,"freeze.json",as_json(result))
    with store.write() as c:
        for name,m in models.items():
            c.execute("""INSERT INTO nirs.mysql_models(release_id,model_name,artifact_id,input_mode,role,provenance)
                      VALUES (%s,%s,%s,'context',%s,%s)""",
                      (VERSION,NAMES[name],m["artifact"],"primary" if name==primary else "challenger",
                       Jsonb(dict(freeze=freeze_ref, experiment="two_stage_multiclass", threshold=m["threshold"]))))
        record_checks(c,"validation",validation_predictions,models,result["validation_predictions"],freeze_ref)
    return result


def record_checks(connection, role, predictions_by_model, models, prediction_ref, freeze_ref):
    for method in models:
        rows = [r for r in predictions_by_model if r["method"]==method]
        spec = dict(role=role, experiment="two_stage_multiclass", freeze=freeze_ref, predictions=prediction_ref,
                    record_ids=digest(canonical(sorted(r["id"] for r in rows)).encode()),
                    sql_prediction_column="binary_any_attack", multiclass_column_in_artifact="prediction")
        check_id = "mysql_grouped_" + digest(canonical([spec, method]).encode())
        connection.execute("""INSERT INTO nirs.mysql_checks(check_id,release_id,model_name,suite,metrics,specification)
                           VALUES (%s,%s,%s,%s,%s,%s)""",
                           (check_id, VERSION, NAMES[method], "grouped_"+role, Jsonb(metrics(rows)), Jsonb(spec)))
        Storage._copy(connection, "mysql_predictions", ["check_id","release_id","record_id","prediction","score"],
                      [(check_id, VERSION, r["id"], r["gate_prediction"], r["gate_score"]) for r in rows])


def evaluate_once(store, directory, frozen):
    freeze_ref = digest(as_json(frozen))
    with store.connect() as c:
        checks = c.execute("""SELECT model_name,metrics,specification FROM nirs.mysql_checks
            WHERE release_id=%s AND suite='grouped_test' AND model_name=ANY(%s)""", (VERSION,list(NAMES.values()))).fetchall()
    if checks:
        refs = {r["specification"]["predictions"] for r in checks}
        if len(checks)!=len(NAMES) or len(refs)!=1 or any(r["specification"]["freeze"]!=freeze_ref for r in checks):
            raise ValueError("Inconsistent frozen test evaluations")
        metrics_by_method = {r["model_name"]:r["metrics"] for r in checks}
        return dict(freeze=freeze_ref, predictions=refs.pop(), metrics={k:metrics_by_method[n] for k,n in NAMES.items()})
    test = read_role(store,"test")
    used = set(frozen["training_groups"] + frozen["validation_groups"])
    if any(r["group"] in used for r in test):
        raise ValueError("Test group appears in development")
    rows, results = [], {}
    for method in NAMES:
        bundle = joblib.load(store.get_artifact(frozen["models"][method]["artifact"]))
        pred = predict(bundle,test)
        results[method] = metrics(pred)
        rows.extend(pred)
    asset = register(store,directory,"test.csv.gz",prediction_bytes(rows))
    with store.write() as c:
        record_checks(c,"test",rows,frozen["models"],asset,freeze_ref)
    return dict(freeze=freeze_ref, predictions=asset, metrics=results)


def run(store, phase, output=OUT):
    # Serialize identical experimental requests across processes, including crash/retry.
    with store.connect() as guard, TemporaryDirectory() as tmp:
        guard.execute("SELECT pg_advisory_xact_lock(hashtextextended(%s,0))", ("training/"+VERSION,))
        spec = protocol(store)
        directory = Path(tmp)
        frozen = existing_freeze(store,spec)
        if not frozen:
            if phase=="evaluate":
                raise ValueError("Freeze the validation choices before opening test")
            frozen = freeze_models(store,directory,spec)
        output.mkdir(parents=True,exist_ok=True)
        install_snapshot(output/"freeze.json",as_json(frozen))
        install_snapshot(output/"validation_predictions.csv.gz",store.get_artifact(frozen["validation_predictions"]).read_bytes())
        if phase=="fit":
            return frozen
        result = evaluate_once(store,directory,frozen)
        install_snapshot(output/"test_results.json",as_json(result))
        install_snapshot(output/"test_predictions.csv.gz",store.get_artifact(result["predictions"]).read_bytes())
        return result


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("fit","evaluate","all"), default="all")
    args = parser.parse_args()
    report = run(Storage(),args.phase)
    if args.phase=="fit":
        print("Frozen models:", ", ".join(report["models"]))
    else:
        print({name:scores["macro_f1"] for name,scores in report["metrics"].items()})
