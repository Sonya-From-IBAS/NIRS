"""Verify, split and export the already-written SQL texts without modifying them."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
import random

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.svm import LinearSVC

if __package__:
    from .audit import HERE, action, mechanism, run, source_rows, views
else:
    from audit import HERE, action, mechanism, run, source_rows, views


def key(text):
    return sha256(text.encode("utf-8")).hexdigest()


def evidence(op):
    if op.verb == "REVOKE":
        return "Команда запрашивает отзыв ранее выданных прав или ролей."
    if op.option:
        return "Запрошена возможность дальнейшей передачи доступа."
    if op.scope == "schema":
        return "Запрошено чтение всех таблиц схемы."
    excess = sorted({name for name, _ in op.rights} - {"SELECT"})
    if excess:
        return "Запрошенные дополнительные права — " + ", ".join(excess) + "."
    return "Запрошены роли чтения или чтение именованных объектов в разрешённой области."


def read_pairs(paths):
    pairs = []
    for path in paths:
        for line_no, row in source_rows(path):
            normal, flagged = (action(row[label]) for label in ("legit", "privilege"))
            domain_keys = (["role/" + role for role, _ in flagged.roles] if flagged.roles
                           else ["db/" + flagged.object[0]])
            records = []
            for label, op in (("legit", normal), ("privilege", flagged)):
                text = row[label]
                records.append({"record_id": key(text), "sql": text, "sql_class": label,
                                "basis": evidence(op), "mask": views(text)["masked"]})
            pairs.append({"pair_id": key(row["legit"] + "\0" + row["privilege"]),
                          "scenario": mechanism(flagged), "keys": domain_keys, "records": records,
                          "source_file": path.name, "source_line": line_no})
    return pairs


def assign_splits(pairs):
    # Keep every named schema and every connected set of read roles in a single split.
    parent = {}
    def root(name):
        while parent[name] != name:
            parent[name] = parent[parent[name]]
            name = parent[name]
        return name
    for pair in pairs:
        for name in pair["keys"]:
            parent.setdefault(name, name)
        first = root(pair["keys"][0])
        for name in pair["keys"][1:]:
            parent[root(name)] = first
    groups = defaultdict(list)
    for pair in pairs:
        groups[root(pair["keys"][0])].append(pair)
    ratios = {"train": .7, "validation": .1, "test": .2}
    totals = Counter(p["scenario"] for p in pairs)
    targets = {s: {k: v * weight for k, v in totals.items()} for s, weight in ratios.items()}
    counts = {s: Counter() for s in ratios}
    for name in sorted(groups, key=lambda g: (-len(groups[g]), key(g))):
        chunk = Counter(p["scenario"] for p in groups[name])
        def loss_change(s):
            return sum(((counts[s][k] + n - targets[s][k])**2 - (counts[s][k] - targets[s][k])**2)
                       / targets[s][k] for k,n in chunk.items())
        split = min(ratios, key=loss_change)
        counts[split].update(chunk)
        for pair in groups[name]:
            pair["split"] = split
    return counts


def model_check(pairs, positive_label="privilege", test_slices=None):
    all_rows = [(p["split"], p["scenario"], p["pair_id"], r["mask"], r["sql_class"] == positive_label)
                for p in pairs for r in p["records"]]
    split, scenario, pair_ids, masks, labels = map(np.asarray, zip(*all_rows))
    train, test, valid = split == "train", split == "test", split == "validation"
    def predict(fit, evaluate):
        vec = TfidfVectorizer(tokenizer=str.split, token_pattern=None, lowercase=False, ngram_range=(1, 2),
                              min_df=1, sublinear_tf=True)
        model = LinearSVC(C=1, dual="auto", random_state=42, max_iter=5000)
        model.fit(vec.fit_transform(masks[fit]), labels[fit])
        return model.predict(vec.transform(masks[evaluate]))
    def score(y, pred, ids):
        tn, fp, fn, tp = confusion_matrix(y, pred, labels=[False, True]).ravel().tolist()
        return {"n": len(y), "macro_f1": round(float(f1_score(y, pred, average="macro")), 4),
                "attacks_found": tp, "attacks_total": tp+fn, "false_positives": fp, "legit_total": fp+tn,
                "both_correct_pairs": len(set(ids)) - len(set(ids[y != pred]))}
    def overlap(evaluate):
        seen = set(masks[train])
        return int(sum(mask in seen for mask in masks[evaluate]))
    results = {s: {**score(labels[e], predict(train, e), pair_ids[e]), "rows_with_train_mask": overlap(e)}
               for s,e in (("validation", valid), ("test", test))}
    known_masks = set(masks[train])
    unseen_test = test & np.asarray([m not in known_masks for m in masks])
    # This slice may contain just one member of a pair; count row outcomes only.
    if unseen_test.any():
        slice_score = score(labels[unseen_test], predict(train, unseen_test), pair_ids[unseen_test])
        del slice_score["both_correct_pairs"]
        results["test_rows_with_unseen_mask"] = slice_score
    result = np.zeros(len(labels), dtype=bool)
    heldout_by_mechanism = {}
    for group in sorted(set(scenario[test])):
        target = test & (scenario == group)
        result[target] = predict(train & (scenario != group), target)
        heldout_by_mechanism[str(group)] = score(labels[target], result[target], pair_ids[target])
    results["test_with_own_mechanism_excluded_from_train"] = score(labels[test], result[test], pair_ids[test])
    results["held_out_details"] = heldout_by_mechanism
    if test_slices:
        test_rows = [r for p in pairs if p["split"]=="test" for r in p["records"]]
        predictions = predict(train, test)
        details = {}
        for name, ids in test_slices.items():
            subset = np.asarray([r["record_id"] in ids for r in test_rows])
            if subset.any():
                detail = score(labels[test][subset], predictions[subset], pair_ids[test][subset])
                del detail["both_correct_pairs"]  # Row slices can contain only one side of a pair.
                details[name] = detail
        results["test_slices"] = details
    return results


def dump_lines(path, rows):
    path.write_bytes("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode())


def main():
    pilot = sorted(HERE.glob("pilot_*.jsonl"))
    paths = pilot + sorted(HERE.glob("full_*.sqlpairs"))
    initial = run(pilot)
    total = run(paths)
    assert initial["pairs"] == 150 and total["pairs"] == 2000, (initial["pairs"], total["pairs"])
    assert total["cross_label_model_masks"] == 0
    pairs = read_pairs(paths)
    splits = assign_splits(pairs)
    models = model_check(pairs)
    for split in splits:
        rows = [{k: r[k] for k in ("record_id", "sql", "sql_class")}
                for p in pairs if p["split"] == split for r in p["records"]]
        random.Random("authored/privilege/" + split).shuffle(rows)
        dump_lines(HERE / f"{split}.jsonl", rows)
    evidence_rows = []
    for p in pairs:
        for r in p["records"]:
            evidence_rows.append({k: p[k] for k in ("pair_id","scenario","split","source_file","source_line")}
                                 | {"record_id":r["record_id"],"basis":r["basis"],"source_kind":"synthetic_llm_authored"})
    dump_lines(HERE / "lineage.jsonl", evidence_rows)
    result = {"pilot": initial, "full": total, "pairs_by_scenario_and_split": splits, "binary_diagnostic": models}
    (HERE / "audit.json").write_bytes((json.dumps(result, ensure_ascii=False, indent=2) + "\n").encode())
    print(json.dumps({"pairs_by_scenario_and_split":splits,"binary_diagnostic":models}))


if __name__ == "__main__":
    main()
