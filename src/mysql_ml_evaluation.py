"""Five-class validation metrics and prespecified SQL-only robustness checks."""

from collections import Counter
from functools import lru_cache
import json
import re

import sqlglot
from sqlglot import exp
from sqlglot.errors import SqlglotError

from mysql_release_features import extract_features
from storage import ROOT
from superviz_observed_parameters import masked_text


CLASSES = ("legit", "sqli", "privilege", "exfiltration", "obfuscated")
COMMENT_FIELDS = ("line_comments", "block_comments", "conditional_comments", "optimizer_hints")
PUBLIC = ROOT / "results/mysql_superviz_balanced"


def _ratio(n, d):
    return n / d if d else None


def class_metrics(truth, predicted):
    """Matrix rows are reference classes. Macro-F1 uses all five labels."""
    truth, predicted = list(truth), list(predicted)
    if len(truth) != len(predicted) or (set(truth) | set(predicted)) - set(CLASSES):
        raise ValueError("Mismatched lengths or invalid five-class decision")
    counts = Counter(zip(truth, predicted))
    matrix = [[counts[a, b] for b in CLASSES] for a in CLASSES]
    per_class = {}
    for i, label in enumerate(CLASSES):
        support = sum(matrix[i])
        selected = sum(row[i] for row in matrix)
        correct = matrix[i][i]
        per_class[label] = {"support": support, "predicted": selected, "correct": correct,
                            "precision": _ratio(correct, selected), "recall": _ratio(correct, support),
                            "f1": _ratio(2 * correct, selected + support)}
    legit = per_class["legit"]
    false_positives = legit["support"] - legit["correct"]
    correct = sum(row["correct"] for row in per_class.values())
    return {
        "rows": len(truth), "correct": correct, "accuracy": _ratio(correct, len(truth)),
        "classes": list(CLASSES), "confusion_matrix": matrix, "per_class": per_class,
        "macro_f1": sum(row["f1"] or 0 for row in per_class.values()) / len(CLASSES) if truth else None,
        "worst_class_recall": min((r["recall"] for r in per_class.values() if r["support"]), default=None),
        "legit_false_positives": false_positives, "legit_fpr": _ratio(false_positives, legit["support"]),
        "legit_false_positive_rates_by_decision": {label: _ratio(counts["legit", label], legit["support"])
                                                   for label in CLASSES if label != "legit"},
    }


def _slice(truth, predicted, indices):
    rows = list(indices)
    result = class_metrics([truth[i] for i in rows], [predicted[i] for i in rows])
    return {"rows": len(rows), "correct": result["correct"], "accuracy": result["accuracy"],
            "recall_by_class": {label: {"correct": stats["correct"], "rows": stats["support"],
                                        "recall": stats["recall"]}
                                for label, stats in result["per_class"].items() if stats["support"]}}


def _matched_pairs(held, predicted, pairs):
    by_id = {row["sql_sha256"]: (row["target_class"], pred)
             for row, pred in zip(held.labels, predicted, strict=True)}
    used = set()
    both = attacks = controls = 0
    for positive, negative in pairs:
        if used.intersection((positive, negative)) or positive == negative:
            raise ValueError("A matched control pair repeats a record")
        used.update((positive, negative))
        if (positive not in by_id or negative not in by_id or
                (by_id[positive][0], by_id[negative][0]) != ("sqli", "legit")):
            raise ValueError("Matched control pair/target missing from this partition")
        attack_ok = by_id[positive][1] == "sqli"
        legit_ok = by_id[negative][1] == "legit"
        attacks += attack_ok
        controls += legit_ok
        both += attack_ok and legit_ok
    return {"pairs": len(pairs), "sqli_correct": attacks, "legit_correct": controls, "both_correct": both,
            "rows_correct": attacks + controls, "rows": 2 * len(pairs)}


@lru_cache(maxsize=16384)
def _neutral_rename(sql):
    """Rename a single bound relation in a restricted, comment-free outer SELECT.

    An outer alias is renamed locally. Renaming a physical table models a
    consistent schema rename. Identifier positions preserve original SQL style.
    """
    try:
        statements = sqlglot.parse(sql, read="mysql")
    except (SqlglotError, RecursionError):
        return None
    if len(statements) != 1 or not isinstance(statements[0], exp.Select):
        return None
    root = statements[0]
    if root.args.get("joins") or root.args.get("with_") or not root.args.get("from_"):
        return None
    if any(n.comments for n in root.walk()) or root.find(exp.Hint):
        return None
    source = root.args["from_"].this
    if not isinstance(source, (exp.Subquery, exp.Table)):
        return None
    if isinstance(source, exp.Table) and (source.db or source.catalog or not isinstance(source.this, exp.Identifier)):
        return None
    alias = source.args.get("alias")
    if alias:
        bound, kind = alias.this, "local_alias"
    elif isinstance(source, exp.Table):
        bound, kind = source.this, "physical_table"
    else:
        return None
    if not isinstance(bound, exp.Identifier) or bound.quoted or not re.fullmatch(r"[a-zA-Z_][a-zA-Z_0-9]*", bound.name):
        return None
    if any(not isinstance(node, (exp.Column, exp.Star, exp.Alias)) for node in root.expressions):
        return None
    # A nested subquery outside the source can hide another alias with the same spelling.
    outer = list(root.walk(prune=lambda n: n is source))
    if any(n is not root and n is not source and isinstance(n, exp.Query) for n in outer):
        return None
    old = bound.name.casefold()
    identifiers = list(root.find_all(exp.Identifier))
    new = "nirs_eval_relation"
    if any(i.name.casefold() == new for i in identifiers):
        return None
    rename = [bound]
    for node in outer:
        if isinstance(node, exp.Column) and node.table:
            if node.db or node.catalog or node.table.casefold() != old:
                return None
            rename.append(node.args["table"])
    # Other references with this spelling could have a separate binding.
    if {id(i) for i in identifiers if i.name.casefold() == old} != {id(i) for i in rename}:
        return None
    spans = []
    for node in rename:
        start, end = node.meta.get("start"), node.meta.get("end")
        if start is None or end is None or sql[start:end + 1].casefold() != old:
            return None
        spans.append((start, end + 1))
        node.set("this", new)
    changed = sql
    for start, end in sorted(spans, reverse=True):
        changed = changed[:start] + new + changed[end:]
    # Verify that the token-preserving edit reparses to the intended AST.
    try:
        if sqlglot.parse_one(changed, read="mysql") != root:
            return None
    except (SqlglotError, RecursionError):
        return None
    return kind, changed


def _rename_probe(held, predicted, predict_rows):
    transformed, cases = [], []
    for index, row in enumerate(held.inputs):
        features = row["features"]
        if (features["command"] != "SELECT" or features["statements"] != 1 or
                any(features[name] for name in COMMENT_FIELDS)):
            continue
        change = _neutral_rename(row["sql_text"])
        if change is None:
            continue
        kind, text = change
        modified = extract_features(text)
        modified.pop("qa_parse_status")
        transformed.append({"sql_text": text, "features": modified})
        cases.append((kind, index))
    after = list(predict_rows(transformed)) if transformed else []
    stats = {kind: {"rows": 0, "flips": 0, "correct_before": 0, "correct_after": 0}
             for kind in ("local_alias", "physical_table")}
    for (kind, ind), decision in zip(cases, after, strict=True):
        if decision not in CLASSES:
            raise ValueError("Invalid prediction for renamed SQL")
        entry = stats[kind]
        entry["rows"] += 1
        entry["flips"] += bool(decision != predicted[ind])
        target = held.labels[ind]["target_class"]
        entry["correct_before"] += bool(predicted[ind] == target)
        entry["correct_after"] += bool(decision == target)
    return {"reference_rows": len(held.inputs), "tested": len(cases), "by_rename": stats}


def evaluate_partition(train, held, predicted, *, predict_rows=None):
    """Evaluate an aligned validation or open diagnostic partition without fitting."""
    if train.split != "train" or held.split not in ("validation", "diagnostic"):
        raise ValueError("Only train-referenced validation or open diagnostics may be evaluated here")
    predicted = list(predicted)
    truth = [row["target_class"] for row in held.labels]
    overall = class_metrics(truth, predicted)
    index = range(len(truth))
    by_basis = {}
    for basis in sorted({r["target_basis"] for r in held.labels}):
        members = [i for i in index if held.labels[i]["target_basis"] == basis]
        by_basis[basis] = {**_slice(truth, predicted, members),
                           "called_obfuscated": sum(predicted[i] == "obfuscated" for i in members)}
    shapes = {masked_text(r["sql_text"]) for r in train.inputs}
    seen = [masked_text(r["sql_text"]) in shapes for r in held.inputs]
    selected = json.loads((PUBLIC / "selection.json").read_text(encoding="utf-8"))["records"]
    public = {r["sql_sha256"] for r in selected if r["split"] == held.split}
    public_indices = [i for i in index if held.labels[i]["sql_sha256"] in public]
    if len(public_indices) != len(public):
        raise ValueError("Incomplete Superviz26 partition for the registered public slices")
    pairs = json.loads((PUBLIC / "stress_pairs.json").read_text(encoding="utf-8"))["pairs"][held.split]
    result = {
        "split": held.split, "excluded_ambiguous": held.excluded_ambiguous, "overall": overall,
        "by_target_basis": by_basis,
        "masked_shapes": {"seen_in_train": _slice(truth, predicted, (i for i in index if seen[i])),
                          "new_to_train": _slice(truth, predicted, (i for i in index if not seen[i]))},
        "superviz26": {
            "all": _slice(truth, predicted, public_indices),
            "sqli_without_comments": _slice(truth, predicted, (i for i in public_indices if truth[i] == "sqli"
                    and not any(held.inputs[i]["features"][k] for k in COMMENT_FIELDS))),
            "seen_in_train": _slice(truth, predicted, (i for i in public_indices if seen[i])),
            "new_to_train": _slice(truth, predicted, (i for i in public_indices if not seen[i])),
            "length_matched_comment_free": _matched_pairs(held, predicted, pairs),
        },
    }
    if predict_rows is not None:
        result["neutral_rename"] = _rename_probe(held, predicted, predict_rows)
    return result
