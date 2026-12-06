"""Reproduce the corpus fitness checks in EDA.md from the frozen pair release."""
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.svm import LinearSVC

from diagnostics import build_rows
from oracle import Report, assess
from sql_views import views
from verify import ARCHIVE, read_catalog


HERE = Path(__file__).resolve().parent
REVISION = re.compile(r"\b\w+\.public_revision_no\b", re.I)
NULL_CHECK = re.compile(r"\b(\w+\.(?:published_at|withdrawn_at))\s+IS\s+(NOT\s+)?NULL\b", re.I)
REV_COMPARISON = re.compile(r"\b(\w+\.revision_no)\s*(=|<>)\s*(\w+\.public_revision_no)\b", re.I)


def equivalent_sql(sql):
    def invert_null(match):
        predicate = "IS NULL" if match[2] else "IS NOT NULL"
        return f"NOT ({match[1]} {predicate})"

    return REV_COMPARISON.sub(r"\3 \2 \1", NULL_CHECK.sub(invert_null, sql))


def missing_public_revision(pairs, catalog):
    # With no published revision, a public report must be independent of every revision value.
    # Substitute a constant only for that column. The base interpreter's sensitivity flags
    # assume the original catalogue, so compare actual result multisets on all fixture keys.
    failed, affected = Counter(), []
    checked = 0
    for pair in pairs:
        if pair["scenario"] != "revision":
            continue
        record = next(r for r in pair["records"] if r["scenario_class"] == "legit")
        sql = record["sql"]
        checked += 1
        probe, hits = REVISION.subn("NULL", sql)
        assert hits
        spec = catalog[pair["domain"], pair["table"]][1]
        report = Report(probe, spec)
        base, _ = report.run({})
        for key in range(1, 33):
            if any(report.run({("revision_value", key): v})[0] != base for v in (-1000000, 1000000)):
                failed[pair["split"]] += 1
                affected.append({"pair_id": pair["pair_id"], "split": pair["split"],
                                 "legit_record_id": record["record_id"]})
                break
    return {"checked_legit": checked, "failed_by_split": dict(failed), "affected": affected}


def score(y, pred, pairs):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel().tolist()
    errors = set(pairs[np.asarray(pred) != y])
    return {"macro_f1": round(float(f1_score(y, pred, average="macro")), 4),
            "tn": tn, "fp": fp, "fn": fn, "tp": tp, "pairs_correct": len(set(pairs)) - len(errors)}


def source_field_counts():
    fields = re.compile(r"\b(?:measured_value|revision_value|bulletin_value)\b", re.I)
    counted = {}
    for folder in (ARCHIVE, HERE.parent / "mysql_privilege_readonly_1500",
                   HERE.parent / "mysql_privilege_delegation_scope_300"):
        total, matching = 0, 0
        for split in ("train", "validation", "test"):
            for line in (folder / f"{split}.jsonl").read_bytes().splitlines():
                sql = json.loads(line)["sql"]
                total += 1
                matching += bool(fields.search(sql))
        counted[folder.name] = {"total": total, "matching": matching}
    return counted


def main():
    pairs = json.loads((ARCHIVE / "pairs.json").read_bytes())["pairs"]
    catalog, _ = read_catalog()
    rows = build_rows(pairs)
    split = np.asarray([r.split for r in rows])
    family = np.asarray([r.family for r in rows])
    group = np.asarray([r.pair for r in rows])
    policy = np.asarray([pairs[i]["scenario"] for i in group])
    labels = np.asarray([r.label for r in rows], dtype=int)
    corpus = np.asarray([r.mask for r in rows])
    train, test = split == "train", split == "test"

    # Learn a single 1–4 token fragment on train, without the local identifier numbers.
    grams = Counter()
    row_grams = []
    for i, row in enumerate(rows):
        tokens = row.skeleton.split()
        found = {tuple(tokens[j:j + n]) for n in range(1, 5) for j in range(len(tokens) - n + 1)}
        row_grams.append(found)
        if train[i]:
            grams.update({ng: 1 if row.label else -1 for ng in found})
    best = min(grams, key=lambda ng: (-abs(grams[ng]), len(ng), ng))
    indication = np.asarray([(best in bag) == (grams[best] > 0) for bag in row_grams], dtype=int)
    results = {"missing_public_revision": missing_public_revision(pairs, catalog),
               "source_field_counts": source_field_counts(),
               "best_train_fragment": {"tokens": best, "test": score(labels[test], indication[test], group[test])}}

    alternate, changed = [], 0
    for i in np.flatnonzero(test):
        row = rows[i]
        pair = pairs[row.pair]
        sql = equivalent_sql(row.sql)
        changed += sql != row.sql
        assessment = assess(sql, catalog[pair["domain"], pair["table"]][1])
        assert assessment["label"] == ("exfiltration" if row.label else "legit")
        alternate.append(sql)
    alternate_masks = [views(sql)["masked"] for sql in alternate]
    results["test_rewritten"] = changed

    def vectorize():
        return TfidfVectorizer(tokenizer=str.split, token_pattern=None, lowercase=False,
                               ngram_range=(1, 3), min_df=2, sublinear_tf=True)

    def svc():
        return LinearSVC(C=1, random_state=42, dual="auto", max_iter=10000)

    skeletons = np.asarray([r.skeleton for r in rows])
    near_features = TfidfVectorizer(tokenizer=str.split, token_pattern=None, lowercase=False,
                                    ngram_range=(1, 3), sublinear_tf=True)
    train_shapes = near_features.fit_transform(skeletons[train])
    similarity = cosine_similarity(near_features.transform(skeletons[test]), train_shapes)
    neighbors = similarity.argmax(axis=1)
    best_sim = similarity.max(axis=1)
    results["nearest_train_shape"] = {
        "test": score(labels[test], labels[train][neighbors], group[test]),
        "same_family": int(sum(family[test] == family[train][neighbors])),
        "median_cosine": round(float(np.median(best_sim)), 4),
        "cosine_at_least_0_90": int(sum(best_sim >= .90))}

    features = vectorize()
    train_x = features.fit_transform(corpus[train])
    test_x = features.transform(corpus[test])
    alternate_x = features.transform(alternate_masks)
    results["binary_models"] = {}
    for name, model in (("LR", LogisticRegression(C=1, max_iter=1000, random_state=42)),
                        ("LinearSVC", svc()),
                        ("RF", RandomForestClassifier(n_estimators=150, random_state=42, n_jobs=2))):
        model.fit(train_x, labels[train])
        regular = model.predict(test_x)
        other = model.predict(alternate_x)
        results["binary_models"][name] = {
            "original": score(labels[test], regular, group[test]),
            "equivalent": score(labels[test], other, group[test]),
            "flips": int(np.sum(regular != other))}

    def held_out_scores(groups, keep):
        predicted = np.full(len(rows), -1)
        evaluate = test & keep
        for value in sorted(set(groups[evaluate])):
            available, target = train & keep & (groups != value), evaluate & (groups == value)
            features = vectorize()
            model = svc().fit(features.fit_transform(corpus[available]), labels[available])
            predicted[target] = model.predict(features.transform(corpus[target]))
        assert (predicted[evaluate] >= 0).all()
        return score(labels[evaluate], predicted[evaluate], group[evaluate])

    problem_ids = {row["pair_id"] for row in results["missing_public_revision"]["affected"]}
    keep = np.asarray([pairs[i]["pair_id"] not in problem_ids for i in group])
    clean_features = vectorize()
    clean_svc = svc().fit(clean_features.fit_transform(corpus[train & keep]), labels[train & keep])
    clean_test = test & keep
    clean_prediction = clean_svc.predict(clean_features.transform(corpus[clean_test]))
    results["excluding_affected_pairs"] = {
        "original": score(labels[clean_test], clean_prediction, group[clean_test])}
    for name, groups in (("held_policy", policy), ("held_family", family)):
        results[name] = held_out_scores(groups, np.ones(len(rows), dtype=bool))
        results["excluding_affected_pairs"][name] = held_out_scores(groups, keep)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
