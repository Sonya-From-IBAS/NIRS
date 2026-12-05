"""Reproduce the original raw classifier, then score independently presented SQL."""
import hashlib
import json
import sys
from pathlib import Path

from sklearn.metrics import confusion_matrix, f1_score

from check_inputs import check

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / "mysql_privilege_joint_eda"
sys.path.insert(0, str(PREVIOUS))
from analyze import load_rows
from probes import text_model

FROZEN = "d45b6b042634a09ebab292f88ec7a58bf681c8fd7ff32c18a4dc3271d0c09893"
TRAIN_IDS = "515d7029f978995365d2e850d7c07e75a079c6e34c3f0fb6842172af72adff27"
LABELS = ["legit", "privilege"]


def evaluate(rows):
    tn, fp, fn, tp = map(int, confusion_matrix([r["expected"] for r in rows],
                                               [r["predicted"] for r in rows], labels=LABELS).ravel())
    macro = f1_score([r["expected"] for r in rows], [r["predicted"] for r in rows],
                     labels=LABELS, average="macro")
    pairs = {r["pair"] for r in rows}
    failed = {r["pair"] for r in rows if r["predicted"] != r["expected"]}
    return dict(correct=tn + tp, total=len(rows), tn=tn, fp=fp, fn=fn, tp=tp,
                recall=tp / (tp + fn), fpr=fp / (tn + fp), macro_f1=float(macro),
                correct_pairs=len(pairs - failed), pairs=len(pairs))


def main():
    frozen = json.loads((HERE / "queries.json").read_bytes())
    canonical = json.dumps(frozen, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    assert hashlib.sha256(canonical).hexdigest() == FROZEN, "challenge or reference labels changed"
    corpus, sources = load_rows()
    cases = frozen["cases"]
    qc = check(cases, corpus)
    train = [r for r in corpus if r.split == "train"]
    val = [r for r in corpus if r.split == "validation"]
    assert hashlib.sha256("\n".join(r.record_id for r in train).encode()).hexdigest() == TRAIN_IDS
    model = text_model().fit([r.sql for r in train], [int(r.label == "privilege") for r in train])
    val_pred = model.predict([r.sql for r in val])
    wrong = {r.record_id for r, p in zip(val, val_pred) if LABELS[p] != r.label}
    prior = json.loads((PREVIOUS / "metrics.json").read_bytes())
    assert sources.keys() == prior["sources"].keys()
    assert all(value["sha256"] == prior["sources"][name]["sha256"] for name, value in sources.items())
    assert len(val) == 420 and wrong == {r["record_id"] for r in prior["probes"]["validation"]["raw"]["errors"]}

    rows = [dict(pair=c["id"], scenario=c["scenario"], expected=k, sql=c[k])
            for c in cases for k in LABELS]
    texts = [r["sql"] for r in rows]
    for r, label, margin in zip(rows, model.predict(texts), model.decision_function(texts)):
        r["predicted"] = LABELS[label]
        r["margin"] = float(margin)
    stats = {s: evaluate([r for r in rows if r["scenario"] == s])
             for s in ("readonly", "delegation", "scope")}
    stats["all"] = evaluate(rows)
    for r in rows:
        r["full_structure_seen_in_train"] = qc["per_case_seen_in_train"][r["pair"] + "/" + r["expected"]]["full_structure"]
    out = {"challenge_sha256": FROZEN, "train_ids_sha256": TRAIN_IDS,
           "validation_reference_errors_reproduced": len(wrong), "overlap": qc["seen_in_train"],
           "metrics": stats, "predictions": rows}
    (HERE / "results.json").write_bytes((json.dumps(out, indent=2, ensure_ascii=False) + "\n").encode())
    for group, metrics in stats.items():
        print(group, metrics)
    for r in rows:
        if r["expected"] != r["predicted"]:
            print("error", r["pair"], r["expected"], r["predicted"])


if __name__ == "__main__":
    main()
