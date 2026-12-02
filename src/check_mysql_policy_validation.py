"""Verify the development repair from its saved predictions and observable inputs."""
import csv
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from math import isclose

from mysql_corpus_design import OUT as CONTEXT, read_gz
from mysql_prepared_features import model_features
from mysql_policy_features import policy_features
from prepare_mysql_joint_split import GROUPED_VERSION, LABELS, load_partition
from storage import ROOT
from train_mysql_grouped import documents
from train_mysql_policy_repair import comparable, portable_record


OLD = ROOT / "results/mysql_grouped_ml"
NEW = ROOT / "results/mysql_policy_repair"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pair_coverage(validation, features, train_vocabulary):
    pairs = defaultdict(list)
    for row in read_gz(CONTEXT / "validation/observations.jsonl.gz"):
        pairs[row["pair"]].append(row["id"])
    coverage = defaultdict(Counter)
    for ids in pairs.values():
        if len(ids) != 2 or sum(validation[i]["target"] == "legit" for i in ids) != 1:
            raise ValueError("Invalid matched validation pair")
        a, b = [features[i] for i in ids]
        attack = next(validation[i] for i in ids if validation[i]["target"] != "legit")
        different = any(a.get(k, 0) != b.get(k, 0) for k in (a.keys() | b.keys()) & train_vocabulary)
        for key in ("all", attack["target"], attack["group"]):
            coverage[key].update(pairs=1, distinguishable=int(different))
    return coverage


def competing_attack_types(validation, features):
    groups = defaultdict(list)
    for rid,row in validation.items():
        if row["target"] not in {"obfuscated", "privilege", "exfiltration"}:
            continue
        # A sparse model represents both an absent column and a zero with zero.
        signature = tuple(sorted((k, v) for k,v in features[rid].items() if v != 0))
        handler = row["input"].get("handler") or {}
        groups[(signature, handler.get("effect"))].append(row)
    counts = Counter()
    by_label = Counter()
    for values in groups.values():
        histogram = Counter(row["target"] for row in values)
        if "obfuscated" not in histogram or len(histogram) < 2:
            continue
        counts["overlapping_signatures"] += 1
        counts["events_with_overlapping_signatures"] += len(values)
        counts["unavoidable_strict_errors_with_only_this_view"] += len(values) - max(histogram.values())
        by_label.update(histogram)
        for r in values:
            if r["target"] == "obfuscated":
                accepted_underlying = (histogram.keys() & set(r["supported_tags"])) - {"obfuscated"}
                counts["obfuscated_accepting_an_observed_competing_type"] += bool(accepted_underlying)
    return dict(counts, primary_counts=by_label, contextual_attack_signatures=len(groups),
                contextual_attack_rows=sum(map(len,groups.values())))


def full_observable_collisions(validation):
    groups = defaultdict(list)
    for row in validation.values():
        event = portable_record(row)
        numeric = tuple(sorted((k, v) for k,v in model_features(event, "full_context").items() if v != 0))
        groups[(next(documents([event])), numeric)].append(row)
    ambiguous = [values for values in groups.values() if len({r["target"] for r in values}) > 1]
    minimum_errors = 0
    by_label = Counter()
    obfuscated = 0
    for values in ambiguous:
        targets = Counter(r["target"] for r in values)
        minimum_errors += len(values) - max(targets.values())
        by_label.update(targets)
        obfuscated += sum(r["target"] == "obfuscated" and bool((set(r["supported_tags"]) & targets.keys()) - {"obfuscated"})
                          for r in values)
    return dict(validation_rows=len(validation), distinct_signatures=len(groups), ambiguous_signatures=len(ambiguous),
                ambiguous_rows=sum(by_label.values()), primary_counts_in_ambiguous_signatures=by_label,
                obfuscated_accepting_an_observed_competing_type=obfuscated,
                minimum_strict_errors_with_only_this_view=minimum_errors)


def read_predictions(path, expected_digest, validation, models):
    if digest(path) != expected_digest:
        raise ValueError(f"Different prediction file: {path}")
    output = defaultdict(dict)
    with gzip.open(path, "rt", encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            rid, name = row["id"], row["method"]
            original = validation[rid]
            if (rid in output[name] or row["target"] != original["target"] or row["group"] != original["group"]
                    or json.loads(row["supported_tags"]) != original["supported_tags"]
                    or row["prediction"] != (row["type_if_flagged"] if int(row["gate_prediction"]) else "legit")):
                raise ValueError("Prediction metadata or routing disagrees with validation")
            output[name][rid] = row
    if set(output) != set(models) or any(set(by_id) != set(validation) for by_id in output.values()):
        raise ValueError("Incomplete methods or unequal observation IDs")
    return output


def summarize(validation, predictions, contextual_ids, features, official):
    confusion = {target: Counter() for target in LABELS}
    obfuscated = Counter()
    false_alarms = Counter({"context": 0, "superviz": 0})
    groups = defaultdict(Counter)
    evidence_slices = defaultdict(Counter)
    for rid, row in validation.items():
        truth, pred = row["target"], predictions[rid]["prediction"]
        confusion[truth][pred] += 1
        evidence = features[rid]
        if not evidence.get("evidence.comparisons"):
            slice_name = "no_comparable_evidence"
        elif evidence.get("evidence.uncompared_clauses", 0):
            slice_name = "comparable_and_recognized_uncompared_clauses"
        else:
            slice_name = "comparable_without_recognized_uncompared_clauses"
        evidence_slices[slice_name].update(rows=1, strict_correct=int(truth == pred),
                                          acceptable=int(pred in row["supported_tags"]))
        if truth == "obfuscated":
            obfuscated.update(support=1, strict=int(pred == truth), acceptable=int(pred in row["supported_tags"]))
        if truth == "legit" and pred != truth:
            false_alarms["context" if rid in contextual_ids else "superviz"] += 1
        if rid in contextual_ids:
            groups[row["group"]].update(rows=1, attacks=int(truth != "legit"), benign=int(truth == "legit"),
                                        missed_gate=int(truth != "legit" and pred == "legit"),
                                        false_alarms=int(truth == "legit" and pred != "legit"),
                                        wrong_type_after_alarm=int(truth != "legit" and pred not in {truth, "legit"}),
                                        strict_errors=int(pred != truth), acceptable_errors=int(pred not in row["supported_tags"]))
    f1 = []
    for label, entries in confusion.items():
        tp, n = entries[label], sum(entries.values())
        predicted = sum(row[label] for row in confusion.values())
        f1.append(2 * tp / (n + predicted))
        if not isclose(tp / n, official["per_class"][label]["recall"]):
            raise ValueError("Class recall differs from the official result")
    macro = sum(f1) / len(f1)
    if not isclose(macro, official["macro_f1"]) or sum(false_alarms.values()) != official["gate"]["false_alarms"]:
        raise ValueError("Validation summary differs from saved confusion counts")
    return dict(macro_f1=macro, strict_confusion=confusion, false_alarms=false_alarms, obfuscated=obfuscated,
                contextual_groups=groups, observed_policy_slices=evidence_slices)


def build():
    old = json.loads((OLD / "freeze.json").read_bytes())
    new = json.loads((NEW / "development.json").read_bytes())
    code = (ROOT / "src/mysql_policy_features.py").read_bytes().replace(b"\r\n", b"\n")
    old_freeze = (OLD / "freeze.json").read_bytes().replace(b"\r\n", b"\n")
    if (new["protocol"]["roles"] != ["train", "validation"] or old["protocol"]["release"] != GROUPED_VERSION
            or new["protocol"]["release"] != GROUPED_VERSION or new["models"].keys() != old["models"].keys()
            or new["validation_ids_sha256"] != old["validation_ids_sha256"]
            or new["protocol"]["baseline_freeze"] != hashlib.sha256(old_freeze).hexdigest()
            or new["protocol"]["code"]["mysql_policy_features.py"] != hashlib.sha256(code).hexdigest()):
        raise ValueError("Incompatible development experiments")
    train_vocab = set()
    for row in load_partition("train", version=GROUPED_VERSION):
        train_vocab.update(policy_features(row["input"]))
    validation = {r["id"]:r for r in load_partition("validation", version=GROUPED_VERSION)}
    contextual_ids = {row["id"] for row in read_gz(CONTEXT / "validation/observations.jsonl.gz")}
    features = {rid:policy_features(row["input"]) for rid, row in validation.items()}
    no_evidence = {rid for rid, fs in features.items() if not fs.get("evidence.comparisons", 0)}
    fallback = {rid for rid, fs in features.items() if not comparable(fs)}
    if new["coverage"]["validation"] != dict(rows=len(validation), comparable_policy=len(validation)-len(fallback),
                                             sql_fallback=len(fallback)):
        raise ValueError("Independent routing coverage differs from the saved model report")
    fields = {k for fs in features.values() for k in fs}
    old_predictions = read_predictions(OLD / "validation_predictions.csv.gz", old["validation_predictions"], validation, old["models"])
    new_predictions = read_predictions(NEW / "validation_predictions.csv.gz", new["predictions"], validation, new["models"])
    result = {}
    for name in old_predictions:
        before, after = old_predictions[name], new_predictions[name]
        compare = ("gate_score", "gate_prediction", "type_if_flagged", "prediction")
        if any(before[r][k] != after[r][k] for r in fallback for k in compare):
            raise ValueError("SQL fallback differs from the historical prediction")
        changes = defaultdict(Counter)
        for rid,row in validation.items():
            truth = row["target"]
            was_correct = before[rid]["prediction"] == truth
            now_correct = after[rid]["prediction"] == truth
            changes[truth].update(corrected=int(now_correct and not was_correct),
                                  regressed=int(was_correct and not now_correct))
        result[name] = dict(baseline=summarize(validation, before, contextual_ids, features, old["models"][name]["validation"]),
                            repaired=summarize(validation, after, contextual_ids, features, new["models"][name]["validation"]),
                            paired_strict_changes=changes)
    return dict(release=GROUPED_VERSION, old_predictions=old["validation_predictions"], new_predictions=new["predictions"],
                validation_rows=len(validation), comparable_policy_rows=len(validation)-len(fallback),
                without_comparisons=dict(Counter(validation[r]["target"] for r in no_evidence)),
                without_comparisons_with_observed_policy=sum(validation[r]["input"]["policy"] is not None for r in no_evidence),
                partial_mandates_with_comparisons=len(fallback-no_evidence),
                sql_fallback_verified_rows_per_model=len(fallback), portable_context_names=dict(
                    train=len(train_vocab), validation=len(fields), shared=len(fields & train_vocab)),
                paired_portable_signal=pair_coverage(validation, features, train_vocab),
                obfuscation_overlap_in_policy_and_handler_view=competing_attack_types(validation, features),
                full_observable_feature_collisions=full_observable_collisions(validation),
                models=result)


if __name__ == "__main__":
    path = NEW / "validation_audit.json"
    path.write_text(json.dumps(build(), indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(path)
