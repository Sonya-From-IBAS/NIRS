"""Diagnose grouped MySQL development errors using the saved validation predictions."""
import csv
import gzip
import json
from collections import Counter, defaultdict
from hashlib import sha256

from mysql_corpus_design import OUT as CONTEXT, read_gz
from mysql_prepared_features import model_features
from prepare_mysql_joint_split import GROUPED_VERSION, LABELS, load_partition
from storage import ROOT
from train_mysql_grouped import documents


BASELINE = ROOT / "results/mysql_grouped_ml"
OUT = ROOT / "results/mysql_policy_repair/diagnosis.json"


def audit_pairs(role, rows, vocabulary):
    pairs = defaultdict(list)
    for item in read_gz(CONTEXT / role / "observations.jsonl.gz"):
        row = rows[item["id"]]
        if row["group"] != "ctx/" + item["component"] or row["target"] != item["reference"]["supported_class"]:
            raise ValueError("Database and contextual lineage differ")
        pairs[item["pair"]].append(row)
    by_label, by_group = defaultdict(Counter), defaultdict(Counter)
    for pair in pairs.values():
        if len(pair) != 2 or sum(row["target"] == "legit" for row in pair) != 1:
            raise ValueError("Expected one matched attack and benign control")
        left, right = pair
        if left["group"] != right["group"]:
            raise ValueError("Related events cross development groups")
        a, b = left["features"]["context"], right["features"]["context"]
        keys = set(a) | set(b)
        # A missing DictVectorizer field and an explicit numeric zero both encode as zero.
        changed = {k for k in keys if a.get(k, 0) != b.get(k, 0)}
        text_a, text_b = documents(pair)
        numeric_a, numeric_b = (model_features(row, "sql_template_parameters") for row in pair)
        numeric_keys = set(numeric_a) | set(numeric_b)
        shared_sql_view = text_a == text_b and all(numeric_a.get(k, 0) == numeric_b.get(k, 0) for k in numeric_keys)
        counts = dict(pairs=1, identical_sql_template_parameter_view=int(shared_sql_view),
                      distinguishable_context=int(bool(changed)), distinguishable_context_in_train_vocabulary=int(bool(changed & vocabulary)))
        attack = next(row["target"] for row in pair if row["target"] != "legit")
        by_label[attack].update(counts)
        by_group[left["group"]].update(counts)
    total = Counter()
    for stats in by_label.values():
        total.update(stats)
    return dict(by_primary_class=dict(by_label), by_group=dict(by_group), total=dict(total))


def policy_coverage(rows, vocabulary):
    output = defaultdict(Counter)
    fields = defaultdict(set)
    for row in rows.values():
        ctx = row["features"]["context"]
        keys = set(ctx)
        active = {k for k, v in ctx.items() if v != 0}
        for key in ("all", row["group"]):
            output[key].update(rows=1, with_policy=int(bool(keys)), active_occurrences=len(active),
                               known_active_occurrences=len(active & vocabulary))
            fields[key].update(keys)
    return {k:dict(stats, distinct=len(fields[k]), distinct_known=len(fields[k] & vocabulary))
            for k,stats in output.items() if stats["with_policy"]}


def baseline_errors(validation, version):
    path = BASELINE / "validation_predictions.csv.gz"
    checksum = sha256(path.read_bytes()).hexdigest()
    if version["protocol"]["release"] != GROUPED_VERSION or checksum != version["validation_predictions"]:
        raise ValueError("Earlier predictions refer to a different experiment")
    seen = defaultdict(set)
    models = defaultdict(lambda: defaultdict(Counter))
    with gzip.open(path, "rt", encoding="utf-8", newline="") as stream:
        for pred in csv.DictReader(stream):
            method, rid, truth = pred["method"], pred["id"], pred["target"]
            row = validation[rid]
            gate, typed, result = int(pred["gate_prediction"]), pred["type_if_flagged"], pred["prediction"]
            if (rid in seen[method] or row["target"] != truth or row["group"] != pred["group"]
                    or row["supported_tags"] != json.loads(pred["supported_tags"])
                    or result != (typed if gate else "legit")):
                raise ValueError("Invalid baseline validation prediction")
            seen[method].add(rid)
            part = models[method][truth]
            part["support"] += 1
            part["alarms"] += gate
            part["strictly_correct"] += result == truth
            part["accepted_any_tag"] += result in row["supported_tags"]
            if truth != "legit":
                part["missed_gate"] += gate == 0
                part["wrong_type_after_alarm"] += gate and typed != truth
                part["correct_type_assuming_attack"] += typed == truth
            elif gate:
                source_kind = "context" if row["input"]["policy"] is not None else "superviz"
                part["false_alarms_" + source_kind] += 1
    if set(seen) != set(version["models"]) or any(group != validation.keys() for group in seen.values()):
        raise ValueError("Incomplete validation predictions")
    for by_class in models.values():
        for label, stats in by_class.items():
            if label == "legit":
                stats["false_alarms_context"] += 0
                stats["false_alarms_superviz"] += 0
            else:
                if stats["missed_gate"] + stats["wrong_type_after_alarm"] + stats["strictly_correct"] != stats["support"]:
                    raise ValueError("Loss decomposition differs from class support")
    return dict(sha256=checksum, models=models)


def build():
    rows = {role:{r["id"]:r for r in load_partition(role, version=GROUPED_VERSION)} for role in ("train", "validation")}
    vocab = {k for r in rows["train"].values() for k in r["features"]["context"]}
    if set(rows["train"]) & set(rows["validation"]):
        raise ValueError("Shared development observations")
    output = dict(release=GROUPED_VERSION, baseline_train_context_features=len(vocab))
    for role, records in rows.items():
        labels = {c:Counter({"observed": 0, "missing": 0}) for c in LABELS}
        for row in records.values():
            labels[row["target"]]["observed" if row["input"]["policy"] is not None else "missing"] += 1
        output[role] = dict(rows=len(records), policy_by_primary_class=labels,
                            context_names=policy_coverage(records,vocab), matched_pairs=audit_pairs(role,records,vocab))
    output["baseline_validation"] = baseline_errors(rows["validation"],json.loads((BASELINE/"freeze.json").read_bytes()))
    return output


if __name__ == "__main__":
    result = build()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2, sort_keys=True)+"\n", encoding="utf-8", newline="\n")
    print(OUT)
