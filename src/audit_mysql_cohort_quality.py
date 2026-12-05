"""Reconcile signal availability, provenance and split overlap on the active MySQL cohorts."""
import json
from collections import Counter, defaultdict
from itertools import combinations

from mysql_diagnostic_evaluation_data import admitted_releases, read_observations, read_scoring_events
from mysql_diagnostic_model_input import diagnostic_contracts, diagnostic_features
from mysql_study_training_features import study_contract_key
from register_mysql_study_training import PUBLIC_DOMAINS, load_training
from register_mysql_study_validation import load_validation
from storage import ROOT, Storage


def cohorts(store):
    releases = admitted_releases()
    diagnostics = read_scoring_events(store, releases, read_observations(store, releases))
    contracts = diagnostic_contracts()
    for row in diagnostics:
        raw = row["input"]
        row["study_features"] = diagnostic_features(raw, contracts.get(study_contract_key(raw)))
    result = {"diagnostic": diagnostics}
    for split, rows in (("train", load_training(store)), ("open", load_validation(store))):
        for origin in ("superviz", "context"):
            result[f"{split}_{origin}"] = [
                r for r in rows if (r["input"]["application"].lower() in PUBLIC_DOMAINS) == (origin == "superviz")
            ]
    return result


def build():
    populations = cohorts(Storage())
    counts, overlap, status_counts, obfuscation = [], [], defaultdict(Counter), []
    identities = defaultdict(lambda: defaultdict(set))
    for name, rows in populations.items():
        split = name.split("_")[0]
        labels_by_sql = defaultdict(set)
        for r in rows:
            labels_by_sql[r["input"]["sql"]].add(r["target"])
        obfuscated = [r["input"] for r in rows if r["target"] == "obfuscated"]
        if obfuscated:
            reproduced = 0
            for raw in obfuscated:
                first, *parts = raw["template"].split("?")
                values = raw["values"]
                if len(parts) == len(values) and all(type(v) is int for v in values):
                    rendered = first + "".join(str(v) + p for v, p in zip(values, parts, strict=True))
                    reproduced += rendered == raw["sql"]
            obfuscation.append(dict(cohort=name, rows=len(obfuscated), reproduced=reproduced,
                other_class=sum(bool(labels_by_sql[r["sql"]] - {"obfuscated"}) for r in obfuscated),
                also_legit=sum("legit" in labels_by_sql[r["sql"]] for r in obfuscated)))
        for label in sorted({r["target"] for r in rows}):
            c = Counter()
            apps, ops = set(), set()
            for row in (r for r in rows if r["target"] == label):
                raw, facts = row["input"], row["study_features"]
                app, op = raw["application"].lower(), raw["operation"]
                apps.add(app)
                ops.add((app, op))
                for key, value in (("id", row["id"]), ("sql", raw["sql"]), ("template", raw["template"]),
                                   ("application", app), ("operation", (app, op))):
                    if value:
                        identities[split][key].add(value)
                known = bool(facts["reference.mandate_known"])
                outside = bool(facts["reference.outside_mandate"])
                c.update(rows=1, known=int(known), denied=int(known and outside),
                         allowed=int(known and not outside), unknown=int(not known),
                         matches_attack=int(known and outside == (label != "legit")),
                         review_known=int(facts["reference.representation_known"]),
                         stage_known=int(facts["reference.stage_known"]),
                         has_sql=int(bool(raw["sql"].strip())), has_template=int(bool(raw["template"].strip())),
                         has_values=int(isinstance(raw.get("values"), list) and bool(raw.get("values"))),
                         mysql=int(raw.get("dialect") in ("mysql", "mysql-8.4")))
                if name.endswith("_superviz"):
                    status_counts[name, raw.get("parameter_status") or "(отсутствует)"][label] += 1
            counts.append(dict(cohort=name, label=label, applications=len(apps), operations=len(ops), **c))
    for first, second in combinations(("train", "open", "diagnostic"), 2):
        for key in ("id", "application", "operation", "template", "sql"):
            a, b = identities[first][key], identities[second][key]
            overlap.append(dict(first=first, second=second, key=key, left=len(a), right=len(b), intersection=len(a & b)))
    status = []
    for (name, value), freq in sorted(status_counts.items()):
        train = status_counts.get(("train_superviz", value), {})
        mode = max(train, key=train.get) if train else None
        status.append(dict(cohort=name, status=value, legit=freq["legit"], sqli=freq["sqli"],
                           train_majority=mode, matches=freq[mode] if mode else None))
    if sum(r["rows"] for r in counts) != 7928 or any(r["intersection"] for r in overlap if r["key"] == "id"):
        raise ValueError("Unexpected active cohort membership")
    return dict(counts=counts, overlap=overlap, parameter_status=status, obfuscation=obfuscation)


if __name__ == "__main__":
    path = ROOT / ".local/full_data_review/quality.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(build(), ensure_ascii=False, indent=2), encoding="utf-8")
