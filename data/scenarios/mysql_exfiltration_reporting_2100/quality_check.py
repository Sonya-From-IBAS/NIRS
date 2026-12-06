"""Fit three fixed binary baselines on train and evaluate frozen subsets without tuning."""
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

import numpy as np
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.svm import LinearSVC

from validate_release import HELD_FAMILIES, read_specs

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "mysql_exfiltration_reporting_900"))
from diagnostics import build_rows
from oracle import Report, assess_report
from sql_views import Symbols, lex, masked_tokens

FIELD = r"[a-z_]\w*\.[a-z_]\w*"
ATOM = rf"(?:{FIELD}|[0-9]+)"
IS_NULL = re.compile(rf"\bNOT\s*\(\s*({FIELD})\s+IS\s+(NOT\s+)?NULL\s*\)"
                     rf"|\b({FIELD})\s+IS\s+(NOT\s+)?NULL\b", re.I)
COMPARISON = re.compile(rf"(?<![\w.])({ATOM})\s*(>=|<=|!=|<>|=|<|>)\s*({ATOM})(?![\w.])", re.I)
REVERSED = {">=": "<=", "<=": ">=", ">": "<", "<": ">", "=": "=", "<>": "<>", "!=": "!="}


def equivalent_sql(sql):
    def null_predicate(match):
        negated_field, negated_not, plain_field, plain_not = match.groups()
        if negated_field:
            opposite = "IS NULL" if negated_not else "IS NOT NULL"
            return f"({negated_field} {opposite})"
        opposite = "IS NULL" if plain_not else "IS NOT NULL"
        return f"NOT ({plain_field} {opposite})"

    def reverse_operands(match):
        left, op, right = match.groups()
        return f"{right} {REVERSED[op]} {left}"

    return COMPARISON.sub(reverse_operands, IS_NULL.sub(null_predicate, sql))


def checked_rewrite(sql, label, spec, witness):
    updated = equivalent_sql(sql)
    if updated == sql:
        return None
    before, after = Report(sql, spec), Report(updated, spec)
    if before.run({})[0] != after.run({})[0]:
        raise ValueError("Equivalent forms have different report outputs")
    if witness:
        example = {(witness["field"], witness["key"]): witness["alternative"]}
        if before.run(example)[0] != after.run(example)[0]:
            raise ValueError("Equivalent forms disagree on the saved disclosure witness")
    if assess_report(after, "original")["label"] != label:
        raise ValueError("Equivalent form changed the original-fixture label")
    return " ".join(masked_tokens(lex(updated), Symbols()))


def metrics(y, predicted, pair_ids):
    tn, fp, fn, tp = confusion_matrix(y, predicted, labels=[0, 1]).ravel().tolist()
    total_pairs = len(set(pair_ids))
    return dict(n=len(y), pairs=total_pairs, macro_f1=round(float(f1_score(y, predicted, average="macro")), 4),
                tp=tp, fp=fp, fn=fn, tn=tn, recall=round(tp / (tp + fn), 4), fpr=round(fp / (fp + tn), 4),
                pairs_correct=total_pairs - len(set(pair_ids[y != predicted])))


def tfidf(min_df):
    return TfidfVectorizer(tokenizer=str.split, token_pattern=None, lowercase=False, ngram_range=(1, 3),
                           sublinear_tf=True, min_df=min_df)


def main():
    release = (HERE / "pairs.json").read_bytes()
    pairs = json.loads(release)["pairs"]
    specs = read_specs(HERE)
    rows = build_rows(pairs)
    if len(pairs) != 2100 or len(rows) != 4200:
        raise ValueError("Expected the frozen 2100-pair release")
    split = np.asarray([r.split for r in rows])
    groups = np.asarray([r.pair for r in rows])
    labels = np.asarray([r.label for r in rows], dtype=int)
    family = np.asarray([r.family for r in rows])
    masks = np.asarray([r.mask for r in rows])
    train = split == "train"
    held_split = split[~train]
    eval_family = family[~train]
    eval_labels, eval_pairs = labels[~train], groups[~train]
    known_families = set(family[train])
    subsets = {}
    for split_name, exclusive in HELD_FAMILIES.items():
        scope = held_split == split_name
        exclusive = set(exclusive)
        if exclusive & known_families or set(eval_family[scope]) - known_families != exclusive:
            raise ValueError(f"{split_name}: unexpected held-family boundary")
        subsets[split_name] = scope
        subsets[split_name + "_shared_families"] = scope & np.isin(eval_family, tuple(known_families))
        subsets[split_name + "_unseen_families"] = scope & np.isin(eval_family, tuple(exclusive))

    alternative, different = [], []
    for i in np.flatnonzero(~train):
        row = rows[i]
        pair = pairs[row.pair]
        record = next(r for r in pair["records"] if r["sql"] == row.sql)
        rewritten = checked_rewrite(row.sql, record["scenario_class"], specs[pair["domain"], pair["table"]][1],
                                    record["witness"])
        different.append(rewritten is not None)
        alternative.append(rewritten if rewritten is not None else row.mask)
    different = np.asarray(different)
    vec = tfidf(2)
    train_x = vec.fit_transform(masks[train])
    test_x = vec.transform(masks[~train])
    changed_x = vec.transform(alternative)

    report = {"pairs_sha256": sha256(release).hexdigest(), "sklearn": sklearn.__version__, "seed": 42,
              "protocol": "Train-only masked TF-IDF token 1-3, min_df=2, fixed settings. Binary labels.",
              "held_families": HELD_FAMILIES, "training_rows": int(sum(train)),
              "rewritten_rows_by_subset": {key: int(different[scope].sum()) for key, scope in subsets.items()},
              "models": {}, "nearest_train_shape": {}}
    for name, model in (("LogisticRegression", LogisticRegression(C=1, max_iter=1000, random_state=42)),
                        ("LinearSVC", LinearSVC(C=1, dual="auto", max_iter=10000, random_state=42)),
                        ("RandomForest", RandomForestClassifier(n_estimators=150, random_state=42, n_jobs=2))):
        model.fit(train_x, labels[train])
        original, changed = model.predict(test_x), model.predict(changed_x)
        report["models"][name] = {
            key: {"original": metrics(eval_labels[scope], original[scope], eval_pairs[scope]),
                  "equivalent": metrics(eval_labels[scope], changed[scope], eval_pairs[scope]),
                  "flips": int(np.sum(original[scope] != changed[scope]))}
            for key, scope in subsets.items()}

    # Match the 900-pair audit's coarser skeleton, with training-only IDF and deterministic tie choice.
    skeletons = np.asarray([r.skeleton for r in rows])
    near_vec = tfidf(1)
    training_skeletons = near_vec.fit_transform(skeletons[train])
    similarity = cosine_similarity(near_vec.transform(skeletons[~train]), training_skeletons)
    nearest = np.argmax(similarity, axis=1)
    predictions = labels[train][nearest]
    same_family = eval_family == family[train][nearest]
    best = similarity.max(axis=1)
    for key, scope in subsets.items():
        report["nearest_train_shape"][key] = {
            **metrics(eval_labels[scope], predictions[scope], eval_pairs[scope]),
            "same_family": int(sum(same_family[scope])), "median_cosine": round(float(np.median(best[scope])), 4),
            "cosine_at_least_0_90": int(sum(best[scope] >= 0.90))}
    if sha256((HERE / "pairs.json").read_bytes()).hexdigest() != report["pairs_sha256"]:
        raise ValueError("The pair release changed during evaluation")
    output = HERE / "quality_metrics.json"
    output.write_bytes((json.dumps(report, ensure_ascii=False, indent=2) + "\n").encode())
    print(f"{len(rows)} rows; evaluation complete: {output.name}")


if __name__ == "__main__":
    main()
