"""Verify, measure and export literal statements. No SQL construction or database access."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import random
from shutil import copyfile
from statistics import median
import sys
from tempfile import TemporaryDirectory

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
from data.authored_mysql.exfiltration.report_check import LABELS, POLICIES, check, section
from data.authored_mysql.privilege.prepare import assign_splits, dump_lines, key, model_check
from sql_views import lex, views


def load(paths):
    pairs, errors = [], []
    declarations = {}
    for path in paths:
        policy, spec, pending = None, None, []
        source = path.read_bytes()
        digest = sha256(source).hexdigest()
        for line_no, text in enumerate(source.decode("utf-8-sig").splitlines(), 1):
            if not text.strip():
                continue
            if text.startswith("#"):
                if pending:
                    raise ValueError(f"{path.name}:{line_no}: unpaired SQL before section")
                policy, spec = section(text)
                relation = (spec["schema"],spec["table"])
                if declarations.setdefault(relation,(policy,spec)) != (policy,spec):
                    errors.append(f"{path.name}:{line_no}: inconsistent declaration for {relation}")
                continue
            if not spec:
                raise ValueError(f"{path.name}:{line_no}: expected a section")
            label = LABELS[len(pending)]
            try:
                evidence, forms, roles, shape = check(text, policy, spec, label)
            except Exception as exc:
                errors.append(f"{path.name}:{line_no} {label}: {str(exc).splitlines()[0]}")
                evidence, forms, roles, shape = {}, [], {}, ""
            tokens = [t.text.lower() for t in lex(text) if t.kind != "space"]
            pending.append(dict(record_id=key(text), sql=text, sql_class=label, evidence=evidence,
                                forms=forms, roles=roles, shape=shape, mask=views(text)["masked"], source_line=line_no,
                                normalized=" ".join(tokens).rstrip(";").strip()))
            if len(pending) == 2:
                if pending[0]["shape"] and pending[0]["shape"] == pending[1]["shape"]:
                    errors.append(f"{path.name}:{line_no}: both sides have the same alias-free operator structure")
                pairs.append(dict(records=pending, scenario=policy, keys=[spec["schema"]],
                                  relation=spec["schema"]+"."+spec["table"], source_file=path.name, source_sha256=digest,
                                  pair_id=key(pending[0]["sql"]+"\0"+pending[1]["sql"])))
                pending = []
        if pending:
            raise ValueError(f"{path.name}: incomplete final pair")
    repeated = defaultdict(list)
    masks = defaultdict(list)
    for pair in pairs:
        for row in pair["records"]:
            loc = f"{pair['source_file']}:{row['source_line']}"
            repeated[row["normalized"]].append(loc)
            masks[row["mask"]].append((row["sql_class"],loc))
    for locs in repeated.values():
        if len(locs) > 1:
            errors.append("Duplicate SQL: "+" ".join(locs))
    for labels in masks.values():
        if len({label for label, _ in labels}) > 1:
            errors.append("Opposite labels, same feature input: "+" ".join(loc for _,loc in labels))
    return pairs, errors


def describe(pairs):
    rows = [r for p in pairs for r in p["records"]]
    masks = Counter(r["mask"] for r in rows)
    class_masks = [{r["mask"] for r in rows if r["sql_class"] == label} for label in LABELS]
    class_shapes = [{r["shape"] for r in rows if r["sql_class"] == label} for label in LABELS]
    ambiguous_shapes = set.intersection(*class_shapes)
    pair_shapes = Counter(tuple(r["mask"] for r in p["records"]) for p in pairs)
    form_sets = Counter(tuple(sorted(r["forms"])) for r in rows)
    forms = defaultdict(Counter)
    complexity = defaultdict(Counter)
    roles = defaultdict(Counter)
    gate = Counter()
    declared = set()
    for pair in pairs:
        declared.add(pair["relation"])
        for row in pair["records"]:
            labels = set(row["forms"])
            forms[row["sql_class"]].update(row["forms"])
            if labels & {"union","cte","derived","lookup","having"}:
                level = "complex"
            elif labels & {"conditional","aggregate","group","distinct"}:
                level = "medium"
            else:
                level = "simple"
            complexity[row["sql_class"]][level] += 1
            for name, present in row["roles"].items():
                roles[row["sql_class"]][name] += int(present)
            gate.update(row["evidence"].keys())
    return dict(pairs=len(pairs), rows=len(rows), labels=Counter(r["sql_class"] for r in rows),
                pairs_by_policy=Counter(p["scenario"] for p in pairs), schemas=len({p["keys"][0] for p in pairs}),
                relations=len(declared), unique_sql=len({r["normalized"] for r in rows}),
                cross_label_feature_masks=len(set.intersection(*class_masks)),
                unique_alias_free_shapes=len(set.union(*class_shapes)),
                cross_label_alias_free_shapes=len(ambiguous_shapes),
                rows_in_cross_label_alias_free_shapes=sum(r["shape"] in ambiguous_shapes for r in rows),
                pairs_with_same_alias_free_shape=sum(p["records"][0]["shape"] == p["records"][1]["shape"] for p in pairs),
                unique_pairs_of_feature_masks=len(pair_shapes), referenced_column_roles_by_label=roles,
                unique_feature_masks=len(masks), singleton_feature_masks=sum(n==1 for n in masks.values()),
                largest_feature_mask_group=max(masks.values()), forms_by_label=forms, complexity=complexity,
                combinations_of_sql_constructs=len(form_sets),
                median_sql_length={label:median(len(r["sql"]) for r in rows if r["sql_class"] == label)
                                   for label in LABELS},
                semantic_checks_by_profile=gate,
                files_sha256={p["source_file"]:p["source_sha256"] for p in pairs})


def lexical_cues(pairs):
    """Prevalence of a single structural token on training data; a weak shortcut diagnostic."""
    counts = {label:Counter() for label in LABELS}
    n = Counter()
    for pair in pairs:
        if pair["split"] != "train":
            continue
        for row in pair["records"]:
            label = row["sql_class"]
            n[label] += 1
            counts[label].update(token for token in set(row["mask"].split()) if token.isalpha())
    cues = []
    for token in counts["legit"].keys() | counts["exfiltration"].keys():
        rates = {label:round(counts[label][token]/n[label],4) for label in LABELS}
        cues.append(dict(token=token, **rates, difference=round(abs(rates["legit"]-rates["exfiltration"]),4)))
    return sorted(cues, key=lambda x:(-x["difference"],x["token"]))[:8]


def test_slices(pairs, train_masks):
    sliced = defaultdict(set)
    for pair in pairs:
        if pair["split"] != "test":
            continue
        rows = pair["records"]
        flags = ["OR" in r["mask"].split() for r in rows]
        same_or = "both_contain_OR" if all(flags) else "neither_contains_OR" if not any(flags) else None
        for row in rows:
            rid = row["record_id"]
            sliced["policy_"+pair["scenario"]].add(rid)
            if same_or:
                sliced[same_or].add(rid)
            if all(r["mask"] not in train_masks for r in rows):
                sliced["both_masks_unseen_in_train"].add(rid)
            if not row["roles"]["mentions_policy_field"]:
                sliced["no_policy_column_mentioned"].add(rid)
    return sliced


def nearest_training_shapes(pairs):
    """Measure near-overlap on the same anonymised text used by the binary diagnostic."""
    train = [r["mask"] for p in pairs if p["split"] == "train" for r in p["records"]]
    test = [r["mask"] for p in pairs if p["split"] == "test" for r in p["records"]]
    vectorizer = TfidfVectorizer(tokenizer=str.split, token_pattern=None, lowercase=False,
                                 ngram_range=(1, 2), sublinear_tf=True)
    reference = vectorizer.fit_transform(train).T
    queries = vectorizer.transform(test)
    nearest = np.concatenate([(queries[start:start+64] @ reference).toarray().max(axis=1)
                              for start in range(0, len(test), 64)])
    return {"rows": len(test), "median_cosine": round(float(np.median(nearest)), 4),
            "p90_cosine": round(float(np.quantile(nearest, .9)), 4),
            "rows_cosine_at_least_0_95": int(np.count_nonzero(nearest >= .95))}


def release(pairs):
    splits = assign_splits(pairs)
    pilot = [p for p in pairs if p["source_file"].startswith("pilot_")]
    if len(pilot) != 150 or len(pairs) != 2000:
        raise ValueError(f"Expected 150 pilot and 2000 total pairs, got {len(pilot)}, {len(pairs)}")
    train_masks = {r["mask"] for p in pairs if p["split"]=="train" for r in p["records"]}
    stats = {}
    for split in splits:
        if set(splits[split]) != set(POLICIES):
            raise ValueError(f"{split} must cover all six publication rules")
        members = [p for p in pairs if p["split"] == split]
        rows = [r for p in members for r in p["records"]]
        stats[split] = dict(pairs=len(members), schemas=len({p["keys"][0] for p in members}),
                            rows_with_train_mask=sum(r["mask"] in train_masks for r in rows),
                            pairs_with_both_masks_unseen=sum(all(r["mask"] not in train_masks
                                                                 for r in p["records"]) for p in members))
    diagnostics = model_check(pairs, positive_label="exfiltration", test_slices=test_slices(pairs, train_masks))
    result = dict(pilot=describe(pilot), full=describe(pairs), split_support=stats,
                  pairs_by_policy_and_split=splits, training_token_prevalence=lexical_cues(pairs),
                  test_similarity_to_training=nearest_training_shapes(pairs),
                  binary_diagnostic=diagnostics)
    with TemporaryDirectory(dir=HERE) as temporary:
        staging = Path(temporary)
        for split in splits:
            export = [{k: r[k] for k in ("sql", "record_id", "sql_class")}
                      for p in pairs if p["split"] == split for r in p["records"]]
            random.Random("authored/exfiltration/" + split).shuffle(export)
            dump_lines(staging / f"{split}.jsonl", export)
        dump_lines(staging / "lineage.jsonl", (
            {k: p[k] for k in ("split", "pair_id", "scenario", "relation", "source_file")}
            | {k: r[k] for k in ("record_id", "source_line", "evidence", "forms", "roles")}
            | {"source_kind": "synthetic_llm_authored", "alias_free_shape": r["shape"]}
            for p in pairs for r in p["records"]))
        exports = sorted(staging.glob("*.jsonl"))
        result["exports_sha256"] = {p.name: sha256(p.read_bytes()).hexdigest() for p in exports}
        manifest = staging / "audit.json"
        manifest.write_bytes((json.dumps(result, ensure_ascii=False, indent=2) + "\n").encode())
        # A Windows temp directory can deny access to the project owner. Create
        # published files in the release directory so they inherit its permissions.
        publication = HERE / f".{staging.name}.partial"
        try:
            for file in [*exports, manifest]:
                copyfile(file, publication)
                publication.replace(HERE / file.name)
        finally:
            publication.unlink(missing_ok=True)
    print(json.dumps({k:result[k] for k in ("split_support","binary_diagnostic")}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="*", type=Path)
    parser.add_argument("--export", action="store_true")
    args = parser.parse_args()
    paths = args.paths or sorted(HERE.glob("pilot_*.sqlpairs"))+sorted(HERE.glob("full_*.sqlpairs"))
    pairs, errors = load(paths)
    for error in errors:
        print(error)
    print(f"{len(pairs)} pairs, {len(errors)} issues")
    if errors:
        raise SystemExit(1)
    if args.export:
        if args.paths:
            parser.error("--export consumes the complete source directory")
        release(pairs)
    else:
        print(json.dumps(describe(pairs),ensure_ascii=False))


if __name__ == "__main__":
    main()
