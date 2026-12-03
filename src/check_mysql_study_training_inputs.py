"""Rebuild both feature matrices from the registered training inputs and audit their coverage."""
import json
from collections import Counter, defaultdict

import numpy as np

from mysql_corpus_design import read_gz
from mysql_study_model_input import fit_study_encoder, study_matrices
from mysql_study_training_features import BASE_FEATURE_NAMES, JOURNAL_FEATURE_NAMES, training_contracts
from mysql_superviz_registry import install_snapshot
from prepare_mysql_corpus import sql_signature
from prepare_mysql_study_training import OUT, require
from storage import Storage, canonical, digest
from train_mysql_grouped import as_json


def identical_feature_groups(matrix, rows):
    """Unavoidable strict single-label errors for exactly equal encoded training vectors."""
    data = matrix.copy()
    data.sum_duplicates()
    data.eliminate_zeros()
    data.sort_indices()
    groups = defaultdict(Counter)
    for i, row in enumerate(rows):
        begin, end = data.indptr[i:i + 2]
        signature = (data.indices[begin:end].tobytes(), data.data[begin:end].tobytes())
        groups[signature][row["target"]] += 1
    mixed = [counts for counts in groups.values() if len(counts) > 1]
    return dict(mixed_groups=len(mixed), rows_in_mixed_groups=sum(sum(c.values()) for c in mixed),
                unavoidable_errors=sum(sum(c.values()) - max(c.values()) for c in mixed))


def check_stage(rows, contracts, references):
    inputs = [r["input"] for r in rows]
    encoder = fit_study_encoder(inputs)
    pair = study_matrices(inputs, contracts, encoder)
    stripped = [{k: v for k, v in raw.items() if k not in ("reference_evidence", "request_id")} for raw in inputs]
    unexposed = study_matrices(stripped, contracts, encoder)
    n = len(JOURNAL_FEATURE_NAMES)
    require((pair.without_journal != unexposed.without_journal).nnz == 0 and
            (pair.with_journal[:, :-n] != unexposed.without_journal).nnz == 0 and
            unexposed.reference_features[:, -n:].nnz == 0, "Journal leaked into shared columns")
    require((pair.with_journal[:, -n:] != pair.reference_features[:, -n:]).nnz == 0,
            "The six journal columns did not reach the estimator matrix")
    controls = defaultdict(list)
    for i, row in enumerate(rows):
        ref = references.get(row["id"])
        if ref and ref["witness_group"] and row["target"] != "legit":
            controls[ref["witness_group"]].append(i)
    require(len(controls) == 2, "Missing planned matched controls")
    for indices in controls.values():
        require(len(indices) == 2, "Incomplete counterfactual pair")
        a, b = indices
        require((pair.with_journal[a] != pair.with_journal[b]).nnz == 0 and
                rows[a]["group"] == rows[b]["group"] and rows[a]["target"] != rows[b]["target"],
                "A matched pair acquired extra information or crossed a group")
    report = dict(rows=len(rows), shared_width=pair.without_journal.shape[1], extended_width=pair.with_journal.shape[1],
                  identical_shared_rows=len(rows), verified_witness_pairs=len(controls))
    return pair, report


def build(rows):
    rows = list(rows)
    manifest = json.loads((OUT / "manifest.json").read_bytes())
    ref_path = OUT / "references.jsonl.gz"
    require(digest(ref_path.read_bytes()) == manifest["sha256"][ref_path.name], "Context reference changed")
    references = {r["id"]: r for r in read_gz(ref_path)}
    by_id = {r["id"]: r for r in rows}
    require(len(rows) == len(by_id) == 5600 and references.keys() <= by_id.keys() and len(references) == 4200,
            "Unexpected training membership")
    require(all(ref["target"] == by_id[rid]["target"] for rid, ref in references.items()), "Context labels changed")
    counts = Counter(r["target"] for r in rows)
    require(counts == {"legit": 2800, "sqli": 700, "privilege": 700, "exfiltration": 700, "obfuscated": 700},
            "Unexpected training labels")
    contracts = training_contracts()
    gate, gate_report = check_stage(rows, contracts, references)
    attacks = [r for r in rows if r["target"] != "legit"]
    typer, type_report = check_stage(attacks, contracts, references)
    type_report["strict_collisions_without_journal"] = identical_feature_groups(typer.without_journal, attacks)
    type_report["strict_collisions_with_journal"] = identical_feature_groups(typer.with_journal, attacks)
    by_class, observable = defaultdict(Counter), defaultdict(Counter)
    shapes = defaultdict(Counter)
    for row, features in zip(rows, np.asarray(gate.reference_features.toarray(), dtype=int), strict=True):
        rid, target = row["id"], row["target"]
        stored = row.get("study_features")
        if stored is not None:
            require(features.tolist() == [stored[k] for k in (*BASE_FEATURE_NAMES, *JOURNAL_FEATURE_NAMES)],
                    "Stored numeric evidence differs from the independent transform")
        effect_report, effect_entitlement, known, outside, rep, omitted, changed, stage, _, _ = features.tolist()
        context = references.get(rid)
        if context:
            require(known == 1 and outside == int(target != "legit") and effect_report + effect_entitlement == 1,
                    "Unverified access on a contextual training input")
            bucket = context["availability"]
            if target != "legit":
                shapes[target][sql_signature(row["input"]["template"])[2]] += 1
        else:
            require(not features.any() and row["input"].get("reference_evidence") is None,
                    "Unexpected synthetic evidence on a Superviz event")
            bucket = "absent"
        by_class[target].update(rows=1, mandate_known=known, representation_known=rep,
                                representation_changed_or_omitted=changed + omitted, stage_known=stage,
                                original_id=int(not context or rid == context["source_id"]), **{bucket: 1})
        observed = "stage_known" if stage else "representation_only" if rep else "unknown"
        observable[observed][target] += 1
    majority = sum(max((n for label, n in values.items() if label != "legit"), default=0)
                   for values in observable.values())
    shape_counts = {label: dict(distinct=len(c), max_pairs_per_shape=max(c.values())) for label,c in shapes.items()}
    require(all(v["distinct"] >= 15 and v["max_pairs_per_shape"] <= 100 for v in shape_counts.values()),
            "Contextual training template diversity outside the declared bounds")
    return dict(rows=len(rows), training_ids_sha256=digest(canonical(sorted(by_id)).encode()),
                coverage_by_target=dict(by_class), visible_coverage_by_target=dict(observable),
                contextual_template_shapes=shape_counts,
                availability_only_attack_majority_correct=majority, attack_rows=len(attacks),
                policy_columns=list(BASE_FEATURE_NAMES), journal_columns=list(JOURNAL_FEATURE_NAMES),
                gate=gate_report, typer=type_report)


if __name__ == "__main__":
    from register_mysql_study_training import load_training
    result = build(load_training(Storage()))
    path = OUT / "matrix_audit.json"
    install_snapshot(path, as_json(result))
    print(as_json(result).decode("utf-8"))
