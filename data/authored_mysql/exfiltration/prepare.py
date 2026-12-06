"""Verify, split and export the already authored log records; no database connection."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import random
from statistics import median
import sys
from tempfile import TemporaryDirectory

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score
from sklearn.svm import LinearSVC

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
from data.authored_mysql.exfiltration.check import check, digest
from data.authored_mysql.privilege.prepare import assign_splits, dump_lines

LABELS = ("legit", "exfiltration")
QUOTAS = {"secret": 667, "profile": 667, "file": 666}


def load(paths):
    pairs, issues = [], []
    seen_sql, seen_canonical = {}, {}
    typed_labels = defaultdict(set)
    for path in paths:
        contents = path.read_bytes()
        checksum = sha256(contents).hexdigest()
        header, pending = None, []
        for line_num, line in enumerate(contents.decode("utf-8-sig").splitlines(), 1):
            if not line.strip():
                continue
            loc = f"{path.name}:{line_num}"
            if line.startswith("#"):
                if pending:
                    raise ValueError(f"{loc}: incomplete previous pair")
                header = line[1:].split()
                if len(header) != 3 or header[0] not in QUOTAS:
                    raise ValueError(f"{loc}: invalid section header")
                continue
            if not header:
                raise ValueError(f"{loc}: missing section header")
            scenario, domain, family = header
            label = LABELS[len(pending)]
            rid = digest(line)
            if rid in seen_sql:
                issues.append(f"{loc}: duplicate of {seen_sql[rid]}")
            seen_sql[rid] = loc
            try:
                result = check(line, scenario, label)
            except Exception as exc:
                result = None
                issues.append(f"{loc} {label}: {str(exc).splitlines()[0]}")
            row = {"sql": line, "sql_class": label, "record_id": rid, "source_line": line_num}
            if result:
                if result.canonical in seen_canonical:
                    issues.append(f"{loc}: same normalized SQL as {seen_canonical[result.canonical]}")
                seen_canonical[result.canonical] = loc
                row.update(mask=result.mask, typed=result.typed, evidence=result.evidence, source=result.source,
                           canonical=result.canonical, fixture_id=result.fixture_id)
                typed_labels[result.typed].add(label)
            pending.append(row)
            if len(pending) == 2:
                if all("source" in r for r in pending) and pending[0]["source"] != pending[1]["source"]:
                    issues.append(f"{loc}: different literal sources in a pair")
                keys = [domain]
                if "source" in pending[0]:
                    keys.append("fixture/" + pending[0]["fixture_id"])
                pairs.append(dict(records=pending, scenario=scenario, family=family, keys=keys,
                                  source_file=path.name, source_hash=checksum,
                                  pair_id=digest(pending[0]["sql"]+"\0"+pending[1]["sql"])))
                pending = []
        if pending:
            raise ValueError(f"{path.name}: incomplete last pair")
    conflicts = {k for k, labels in typed_labels.items() if len(labels)>1}
    if conflicts:
        for pair in pairs:
            for row in pair["records"]:
                if row.get("typed") in conflicts:
                    issues.append(f"{pair['source_file']}:{row['source_line']}: conflicting typed view")
    return pairs, issues


def describe(pairs):
    rows = [r for p in pairs for r in p["records"]]
    widths = Counter()
    forms = defaultdict(Counter)
    complexity = defaultdict(Counter)
    unrestricted = defaultdict(Counter)
    filter_sensitive = Counter()
    for pair in pairs:
        a, b = [r["evidence"]["output_columns"] for r in pair["records"]]
        widths["same" if a == b else "legit_wider" if a > b else "positive_wider"] += 1
        for row in pair["records"]:
            forms[row["sql_class"]].update(row["evidence"]["outer_clauses"])
            complexity[row["sql_class"]][row["evidence"]["complexity"]] += 1
            unrestricted[pair["scenario"]][row["sql_class"]] += int(row["evidence"]["unrestricted_select"])
            if {"secret","document"} & set(row["evidence"]["filter_roles"]):
                filter_sensitive[row["sql_class"]] += 1
    signatures = {field: [{r[field] for r in rows if r["sql_class"] == label} for label in LABELS]
                  for field in ("mask", "typed")}
    labels = [r["sql_class"] == "exfiltration" for r in rows]
    length = [len(r["sql"]) for r in rows]
    cols = [r["evidence"]["output_columns"] for r in rows]
    levels = [{"simple":0,"medium":1,"complex":2}[r["evidence"]["complexity"]] for r in rows]
    return dict(pairs=len(pairs), rows=len(rows), labels=Counter(r["sql_class"] for r in rows),
                domains=len({p["keys"][0] for p in pairs}), unique_sql=len({r["sql"] for r in rows}),
                unique_normalized_sql=len({r["canonical"] for r in rows}),
                unique_literal_sources=len({p["keys"][1] for p in pairs}),
                fixture_input_rows=Counter(p["records"][0]["evidence"]["fixture_rows"] for p in pairs),
                pairs_with_identical_blind_view=sum(p["records"][0]["mask"]==p["records"][1]["mask"] for p in pairs),
                positive_without_direct_secret_or_document=Counter(p["scenario"] for p in pairs
                    if not {"document","secret"} & set(p["records"][1]["evidence"]["direct_roles"])),
                by_scenario=Counter(p["scenario"] for p in pairs),
                families_by_scenario={s:len({p["family"] for p in pairs if p["scenario"] == s}) for s in QUOTAS},
                forms={k:{"unique":len(groups[0] | groups[1]), "opposite_labels":len(groups[0] & groups[1])}
                       for k, groups in signatures.items()},
                unique_pairs_of_typed_forms=len({tuple(r["typed"] for r in p["records"]) for p in pairs}),
                pair_widths=widths, output_columns_auc=round(roc_auc_score(labels, cols),4),
                complexity_auc=round(roc_auc_score(labels,levels),4),
                length_auc=round(roc_auc_score(labels, length),4),
                median_chars={label:median(len(r["sql"]) for r in rows if r["sql_class"]==label) for label in LABELS},
                query_clauses_by_label=forms, complexity=complexity, no_where_or_limit=unrestricted,
                sensitive_field_in_filter=filter_sensitive,
                files_sha256={p["source_file"]:p["source_hash"] for p in pairs})


def metrics(rows, predictions):
    true = np.array([r["sql_class"] == "exfiltration" for r in rows])
    tn, fp, fn, tp = confusion_matrix(true, predictions, labels=[False, True]).ravel().tolist()
    return dict(rows=len(rows), macro_f1=round(float(f1_score(true, predictions, average="macro",
                        labels=[False, True], zero_division=0)),4),
                recall=round(tp/(tp+fn),4) if tp+fn else None,
                fpr=round(fp/(tn+fp),4) if tn+fp else None,
                true_positive=tp, attacks=tp+fn, false_positive=fp, legit=tn+fp)


def classify(train, target, view):
    vectorizer = TfidfVectorizer(tokenizer=str.split, token_pattern=None, lowercase=False,
                                 ngram_range=(1,2), sublinear_tf=True)
    training = vectorizer.fit_transform([r[view] for r in train])
    model = LinearSVC(C=1, dual="auto", max_iter=5000, random_state=42)
    model.fit(training, [r["sql_class"]=="exfiltration" for r in train])
    return model.predict(vectorizer.transform([r[view] for r in target]))


def diagnostics(pairs):
    def select(split, condition=lambda p: True):
        return [r for p in pairs if p["split"] == split and condition(p) for r in p["records"]]
    train, val, test = [select(s) for s in ("train", "validation", "test")]
    output = {}
    # Test if the labels can be separated without learning any combination of fields.
    output["direct_secret_or_document_rule"] = metrics(test, [
        bool({"secret", "document"} & set(row["evidence"]["direct_roles"])) for row in test])
    for view in ("mask", "typed"):
        known = {r[view] for r in train}
        result = {}
        for name, rows in (("validation",val), ("test",test)):
            predicted = classify(train, rows, view)
            score = metrics(rows, predicted)
            score["exact_views_seen_train"] = sum(r[view] in known for r in rows)
            score["both_correct_pairs"] = sum(all((r["sql_class"] == "exfiltration") == out
                                                  for r,out in zip(rows[j:j+2],predicted[j:j+2]))
                                              for j in range(0,len(rows),2))
            result[name] = score
            if name == "test":
                for scenario in QUOTAS:
                    ids = {r["record_id"] for r in select("test", lambda p: p["scenario"]==scenario)}
                    idx = [j for j,r in enumerate(rows) if r["record_id"] in ids]
                    result["test_"+scenario] = metrics([rows[j] for j in idx], predicted[idx])
                fresh = [j for j in range(0,len(rows),2) if all(r[view] not in known for r in rows[j:j+2])]
                idx = [i for j in fresh for i in (j,j+1)]
                if idx:
                    result["test_both_forms_unseen"] = metrics([rows[j] for j in idx], predicted[idx])
                for tag, condition in (
                    ("same_width_and_complexity", lambda a,b:
                     a["evidence"]["output_columns"]==b["evidence"]["output_columns"]
                     and a["evidence"]["complexity"]==b["evidence"]["complexity"]),
                    ("value_through_expression", lambda a,b:
                     not {"document","secret"} & set(b["evidence"]["direct_roles"])),
                    ("identical_blind_view", lambda a,b:a["mask"]==b["mask"])):
                    idx = [i for j in range(0,len(rows),2) if condition(*rows[j:j+2]) for i in (j,j+1)]
                    if idx:
                        result["test_"+tag] = metrics([rows[j] for j in idx],predicted[idx])
        output[view] = result
    heldout, combined, allpred = {}, [], []
    for scenario in QUOTAS:
        fit = select("train", lambda p: p["scenario"] != scenario)
        rows = select("test", lambda p: p["scenario"] == scenario)
        predicted = classify(fit, rows, "typed")
        heldout[scenario] = metrics(rows, predicted)
        combined.extend(rows)
        allpred.extend(predicted)
    output["typed_unseen_scenario"] = {"combined":metrics(combined,allpred), **heldout}
    # Simulate opaque field names on the very same test rows. Only features change.
    role_tokens = {"SECRET","DOCUMENT","CONTACT","PERSON","NAME"}
    unknown = [dict(r,typed=" ".join("OTHER" if t in role_tokens else t for t in r["typed"].split())) for r in test]
    output["typed_all_roles_unknown_at_inference"] = metrics(test,classify(train,unknown,"typed"))
    vec = TfidfVectorizer(tokenizer=str.split,token_pattern=None,lowercase=False,ngram_range=(1,2),sublinear_tf=True)
    ref = vec.fit_transform([r["typed"] for r in train]).T
    examples = vec.transform([r["typed"] for r in test])
    near = np.concatenate([(examples[i:i+64] @ ref).toarray().max(axis=1) for i in range(0,len(test),64)])
    output["test_nearest_train_typed"] = {"median_cosine":round(float(np.median(near)),4),
        "p90_cosine":round(float(np.quantile(near,.9)),4),"rows_at_least_0_95":int(sum(near>=.95)),"rows":len(test)}
    return output


def publish(pairs):
    pilot = [p for p in pairs if p["source_file"].startswith("pilot_")]
    if Counter(p["scenario"] for p in pilot) != dict.fromkeys(QUOTAS,50):
        raise ValueError("Wrong pilot balance")
    if Counter(p["scenario"] for p in pairs) != QUOTAS:
        raise ValueError("Incomplete release")
    split_counts = assign_splits(pairs)
    if any(set(split_counts[s]) != set(QUOTAS) for s in split_counts):
        raise ValueError("Scenario absent from a split")
    result = dict(pilot=describe(pilot), full=describe(pairs), pairs_by_scenario_and_split=split_counts,
                  split_domains={s:len({p["keys"][0] for p in pairs if p["split"]==s}) for s in split_counts},
                  binary_diagnostics=diagnostics(pairs))
    with TemporaryDirectory(dir=HERE) as tmp:
        directory = Path(tmp)
        for split in split_counts:
            rows = [{k:r[k] for k in ("sql","record_id","sql_class")}
                    for p in pairs if p["split"]==split for r in p["records"]]
            random.Random("exposure/"+split).shuffle(rows)
            dump_lines(directory / f"{split}.jsonl", rows)
        dump_lines(directory / "lineage.jsonl", (
            {k:p[k] for k in ("split","pair_id","scenario","family","source_file")}
            | {k:r[k] for k in ("record_id","source_line","evidence")}
            | {"domain":p["keys"][0], "fixture_id":p["keys"][1].split("/",1)[1],
               "typed_shape":digest(r["typed"]), "source_kind":"synthetic_llm_authored"}
            for p in pairs for r in p["records"]))
        exports = sorted(directory.glob("*.jsonl"))
        result["exports_sha256"] = {p.name:sha256(p.read_bytes()).hexdigest() for p in exports}
        manifest = directory / "audit.json"
        manifest.write_bytes((json.dumps(result,ensure_ascii=False,indent=2)+"\n").encode())
        # Stage each public file under the project ACL, then atomically replace it; manifest last.
        staged = HERE / (directory.name+".partial")
        try:
            for part in [*exports,manifest]:
                staged.write_bytes(part.read_bytes())
                staged.replace(HERE / part.name)
        finally:
            staged.unlink(missing_ok=True)
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("paths", nargs="*",type=Path)
    cli.add_argument("--export",action="store_true")
    cli.add_argument("--pilot",action="store_true")
    args = cli.parse_args()
    if args.export and (args.paths or args.pilot):
        cli.error("--export needs the entire release")
    files = args.paths or sorted(HERE.glob("pilot_*.sqlpairs"))+([] if args.pilot else sorted(HERE.glob("full_*.sqlpairs")))
    pairs, errors = load(files)
    for error in errors:
        print(error)
    print(f"{len(pairs)} pairs, {len(errors)} issues")
    if errors:
        raise SystemExit(1)
    if args.export:
        print(json.dumps(publish(pairs)["binary_diagnostics"]))
    else:
        print(json.dumps(describe(pairs)))
