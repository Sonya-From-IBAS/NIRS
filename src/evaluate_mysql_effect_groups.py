"""Replay the five original development folds with the frozen operation-fact pilot."""

import csv
from collections import Counter, defaultdict

import sklearn

from diagnose_mysql_group_models import BATCH, OUT as BASELINE, PARAMS, admitted_pairs, context_parts, load_contracts, metrics
from ml_models import SEED
from mysql_effect_pilot import DATA, OUT as PILOT, digest, evaluate, load_facts
from plan_mysql_family_splits import emit_csv, read_lines
from prepare_mysql_first_batch import load_json, write_json


OUT = PILOT.parent / "mysql_effect_groups"


def frozen_inputs():
    manifest = load_json(PILOT / "run.json")
    sources = [BATCH / "manifest.json", DATA / "contracts.json", DATA / "legacy_effects.tsv", DATA / "development_fit.jsonl"]
    hashes = {p.relative_to(BATCH.parent).as_posix(): digest(p) for p in sources}
    if any(manifest["sha256"][k] != v for k, v in hashes.items()):
        raise ValueError("Input differs from the published pilot")
    if (manifest["seed"], manifest["model_parameters"]) != (SEED, PARAMS):
        raise ValueError("Pilot model configuration has changed")

    legacy = admitted_pairs()
    additions = read_lines(DATA / "development_fit.jsonl")
    catalog = load_json(DATA / "contracts.json")
    catalog["applications"] = {k: v for k, v in catalog["applications"].items() if v["role"] == "development_fit"}
    apps = Counter(r["input"]["application"] for r in additions)
    if (apps != {"herbarium_index": 72, "audio_inventory": 72} or apps.keys() != catalog["applications"].keys()
            or any(r["role"] != "development_fit" or r["group"] != r["input"]["application"] for r in additions)):
        raise ValueError("Unexpected training additions")
    facts = load_facts(legacy, catalog)
    contracts = load_contracts()
    for app, spec in catalog["applications"].items():
        for route, detail in spec["routes"].items():
            contracts[app, route] = detail["effect"], catalog["request_to_policy"]
    parts = {r["id"]: context_parts(r["input"], contracts) for r in legacy + additions}
    return legacy, additions, facts, parts, hashes


def verify_predictions(predictions, legacy):
    ids = {r["id"] for r in legacy}
    keys = {(r["training"], r["mode"], r["model"], r["id"]) for r in predictions}
    expected = {(t, m, c, i) for t in ("original", "expanded") for m in ("context", "facts", "facts_rights_hidden")
                for c in PARAMS for i in ids}
    if keys != expected or len(predictions) != len(keys):
        raise ValueError("Missing or duplicate out-of-fold predictions")
    with (BASELINE / "predictions.csv").open(encoding="utf-8-sig", newline="") as f:
        archived = {(r["model"], r["id"]): r for r in csv.DictReader(f) if r["mode"] == "context"}
    gates = defaultdict(set)
    for r in predictions:
        gates[r["training"], r["model"], r["id"]].add(r["gate"])
        if (r["training"], r["mode"]) == ("original", "context"):
            before = archived.pop((r["model"], r["id"]))
            if any(str(r[k]) != before[k] for k in ("group", "application", "pair", "equal_sql", "truth", "gate",
                                                     "type_if_flagged", "prediction")):
                raise ValueError("The original diagnostic predictions changed")
    if archived or any(len(v) != 1 for v in gates.values()):
        raise ValueError("Archive or shared binary-stage mismatch")


def summarize(predictions):
    scopes = defaultdict(list)
    for p in predictions:
        for level, key in [("pooled", "all"), ("fold", p["cohort"]), ("application", p["application"])]:
            scopes[level, key, p["training"], p["mode"], p["model"]].append(p)
    scores, classes = [], []
    for (level, key, training, mode, model), rows in scopes.items():
        head = dict(scope=level, name=key, training=training, mode=mode, model=model)
        overall, by_class = metrics(rows)
        missed = overall["attacks"] - overall["gate_detected"]
        wrong_type = sum(r["truth"] != "legit" and r["gate"] and r["prediction"] != r["truth"] for r in rows)
        scores.append({**head, **overall, "missed_attacks": missed, "wrong_type_after_detection": wrong_type})
        classes.extend({**head, **r} for r in by_class)
    return scores, classes


def plot_folds(scores, path):
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.figure import Figure

    table = {(r["name"], r["model"], r["training"], r["mode"]): r for r in scores if r["scope"] == "fold"}
    folds = {"case_review": "Учёт дел", "duty_registry+project_office": "Дежурства и проектный офис",
             "field_laboratory": "Полевая лаборатория", "warehouse_dispatch": "Склад", "museum_loans": "Музей"}
    columns = [("original", "context"), ("expanded", "context"), ("expanded", "facts"), ("expanded", "facts_rights_hidden")]
    palette = LinearSegmentedColormap.from_list("pairs", ["#f7f9fc", "#b8d8e2", "#155978"])
    fig = Figure(figsize=(13, 3.8))
    axes = fig.subplots(1, 3, sharey=True)
    for ax, (model, title) in zip(axes, [("LogisticRegression", "Logistic Regression"), ("LinearSVC", "LinearSVC"),
                                         ("RandomForest", "Random Forest")], strict=True):
        cells = [[table[fold, model, t, m] for t, m in columns] for fold in folds]
        ax.imshow([[r["pair_accuracy"] for r in group] for group in cells], aspect="auto", cmap=palette, vmin=0, vmax=1)
        for i, group in enumerate(cells):
            for j, r in enumerate(group):
                ax.text(j, i, f'{r["pair_hits"]}/{r["pairs"]}', ha="center", va="center", fontsize=10,
                        color="white" if r["pair_accuracy"] >= 0.8 else "#172d3b")
        ax.set_xticks(range(len(columns)), ["Исходно", "Данные", "Данные\nи поля", "Права\nскрыты"], fontsize=9)
        ax.set_yticks(range(len(folds)), list(folds.values()), fontsize=10)
        ax.tick_params(length=0)
        ax.set_title(title, fontsize=12, pad=8)
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.suptitle("Полностью верные пары при переносе на отложенную группу", fontsize=15)
    fig.subplots_adjust(left=0.19, right=0.99, top=0.80, bottom=0.14, wspace=0.11)
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor="white")


def main():
    legacy, additions, facts, parts, hashes = frozen_inputs()
    groups = sorted({r["group"] for r in legacy})
    preds, splits = [], []
    metadata = {r["id"]: r for r in legacy}
    if len(groups) != 5:
        raise ValueError("Expected the five original groups")
    for group in groups:
        held = [r for r in legacy if r["group"] == group]
        base = [r for r in legacy if r["group"] != group]
        cohort = "+".join(sorted({r["input"]["application"] for r in held}))
        for training, train in [("original", base), ("expanded", base + additions)]:
            splits.append(dict(group=group, cohort=cohort, training=training, fit_rows=len(train), held_rows=len(held),
                               fit_groups=sorted({r["group"] for r in train})))
            for p in evaluate(train, held, parts, facts, cohort, training):
                item = metadata[p["id"]]["input"]
                p.update(group=group, application=item["application"],
                         rights_change=facts[item["application"], item["operation"]][2])
                preds.append(p)
        print(f"Finished {cohort}: {len(held)} held-out observations", flush=True)
    verify_predictions(preds, legacy)
    scores, classes = summarize(preds)
    OUT.mkdir(parents=True, exist_ok=True)
    for name, rows in [("predictions", preds), ("metrics", scores), ("classes", classes)]:
        emit_csv(OUT / (name + ".csv"), list(rows[0]), rows)
    counts = Counter((r["target"], parts[r["id"]][2]["outside_total"],
                      facts[r["input"]["application"], r["input"]["operation"]][2]) for r in legacy)
    feature_counts = [dict(truth=label, policy_violations=violations, rights_change=rights, rows=n)
                      for (label, violations, rights), n in sorted(counts.items())]
    emit_csv(OUT / "feature_counts.csv", list(feature_counts[0]), feature_counts)
    plot_folds(scores, OUT / "folds.png")
    write_json(OUT / "run.json", dict(scope="original five development folds", seed=SEED, sklearn=sklearn.__version__,
                                     parameters=PARAMS, splits=splits, sha256=hashes,
                                     baseline_rows_verified=len(legacy) * len(PARAMS)))


if __name__ == "__main__":
    main()
