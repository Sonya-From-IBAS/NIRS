"""Verify candidate predictions and model nominations and export their paired summary."""
import csv
import gzip
import json
from collections import Counter, defaultdict
from hashlib import sha256
from math import isclose, isfinite
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/mysql_study_type_candidates"
PARENT = ROOT / "results/mysql_reference_study_v1"
PREVIOUS = ROOT / "results/mysql_reference_transfer_audit"
DATA = ROOT / "data/scenarios/mysql_reference_study_v1"
BASE = "legacy_full"
ORDINARY = {"privilege", "exfiltration"}
ATTACKS = ORDINARY | {"sqli", "obfuscated"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_json(path):
    return json.loads(path.read_bytes())


def checksum(path):
    return sha256(path.read_bytes()).hexdigest()


def csv_rows(path, expected_hash):
    require(checksum(path) == expected_hash, f"Prediction checksum differs for {path.name}")
    with gzip.open(path, "rt", encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def reference(role):
    folder = DATA / role
    path = folder / "references.jsonl.gz"
    require(checksum(path) == load_json(folder / "manifest.json")["sha256"][path.name], "Wrong reference")
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    return by_id(rows)


def by_id(rows):
    indexed = {r["id"]: r for r in rows}
    require(len(indexed) == len(rows), "Repeated event ID")
    return indexed


def type_counts(ids, records, column, refs):
    confusion = Counter((records[i]["target"], records[i][column]) for i in ids)
    ordinary = [i for i in ids if records[i]["target"] in ORDINARY]
    faults = [i for i in ordinary if refs[i]["cause"] == "technical_fault"]
    return dict(obfuscated=sum(n for (y, _), n in confusion.items() if y == "obfuscated"),
                tp=confusion["obfuscated", "obfuscated"], ordinary=len(ordinary), faults=len(faults),
                fp_all_base=sum(records[i][column] == "obfuscated" for i in ordinary),
                fp_fault=sum(records[i][column] == "obfuscated" for i in faults)), confusion


def class_summary(votes):
    support = sum(n for (y, _), n in votes.items() if y == "obfuscated")
    predicted = sum(n for (_, p), n in votes.items() if p == "obfuscated")
    tp = votes["obfuscated", "obfuscated"]
    return dict(obfuscated_predictions=predicted, obfuscated_precision=tp/predicted if predicted else None,
                obfuscated_recall=tp/support, obfuscated_f1=2*tp/(support+predicted))


def verify_type(saved, votes, labels, counts):
    require(saved["confusion"] == [[votes[y, k] for k in labels] for y in labels], "Mismatch in type confusion")
    require((saved["classes"]["obfuscated"]["support"], saved["classes"]["obfuscated"]["correct"],
             saved["ordinary_attacks"], saved["ordinary_technical_faults"], saved["ordinary_called_obfuscated"],
             saved["technical_faults_called_obfuscated"]) ==
            tuple(counts[k] for k in ("obfuscated","tp","ordinary","faults","fp_all_base","fp_fault")),
            "Mismatch in obfuscation or fault counts")


def verify_populations(reported, records, refs, type_labels, final_labels):
    scopes = defaultdict(list)
    for i, row in records.items():
        scopes["all"].append(i)
        if i in refs:
            scopes["context"].append(i)
            scopes[refs[i]["application"]].append(i)
        else:
            require(row["target"] in {"sqli", "legit"}, "Unexpected public validation label")
            scopes["superviz26"].append(i)
    require(len(scopes["context"]) == 900 and len(scopes["superviz26"]) == 300, "Different validation sources")
    for scope, ids in scopes.items():
        attacks = [i for i in ids if records[i]["target"] != "legit"]
        counts, votes = type_counts(attacks, records, "type_if_flagged", refs)
        verify_type(reported[scope]["type_only"], votes, type_labels, counts)
        counts, votes = type_counts(ids, records, "prediction", refs)
        saved = reported[scope]["end_to_end"]
        require(saved["confusion"] == [[votes[y,k] for k in final_labels] for y in final_labels] and
                saved["obfuscated"]["support"] == counts["obfuscated"] and saved["obfuscated"]["correct"] == counts["tp"]
                and saved["ordinary_attacks"] == counts["ordinary"] and saved["ordinary_technical_faults"] == counts["faults"]
                and saved["ordinary_called_obfuscated"] == counts["fp_all_base"] and
                saved["technical_faults_called_obfuscated"] == counts["fp_fault"], "Invalid scope summary")
    public_apps = reported.keys() - scopes.keys()
    require({s.lower() for s in public_apps} == {"ourairports","sakila"}, "Unexpected public application scopes")
    for app in public_apps:
        for field in ("type_only","end_to_end"):
            totals = reported[app][field]
            require(totals["ordinary_attacks"] == totals["ordinary_technical_faults"] ==
                    totals["ordinary_called_obfuscated"] == totals["technical_faults_called_obfuscated"] == 0,
                    "Contextual attack in a public application")
    for field in ("type_only","end_to_end"):
        combined = reported["superviz26"][field]["confusion"]
        for i,row in enumerate(combined):
            require(all(n == sum(reported[a][field]["confusion"][i][j] for a in public_apps) for j,n in enumerate(row)),
                    "Public application confusion totals differ")


def rank_arms(arms, counts, order):
    def dominates(a, b):
        return (a["tp"] >= b["tp"] and a["fp_fault"] <= b["fp_fault"] and a["fp_all_base"] <= b["fp_all_base"]
                and (a["tp"], a["fp_fault"]) != (b["tp"], b["fp_fault"]))
    accepted = [a for a in arms if dominates(counts[a], counts[BASE])]
    if accepted:
        return min(accepted, key=lambda a: (-counts[a]["tp"], counts[a]["fp_fault"], counts[a]["fp_all_base"],
                                             order.index(a))), "improves_with_guards"
    n_positive, n_fault = counts[BASE]["obfuscated"], counts[BASE]["faults"]
    return min(arms, key=lambda a: (counts[a]["fp_fault"]*n_positive - counts[a]["tp"]*n_fault,
                                    counts[a]["fp_all_base"], -counts[a]["tp"], order.index(a))), "exploratory"


def checked_oof(plan, oof):
    refs = reference("train")
    old = by_id(csv_rows(PREVIOUS / "type_oof_predictions.csv.gz", plan["prior_oof_predictions_sha256"]))
    current = by_id(csv_rows(OUT / "oof_predictions.csv.gz", oof["predictions_sha256"]))
    require(old.keys() == current.keys() == {i for i,r in refs.items() if r["target"] in ORDINARY | {"obfuscated"}},
            "OOF cohort differs")
    groups = defaultdict(list)
    for i, row in current.items():
        require(refs[i]["target"] == row["target"] == old[i]["target"] and
                "ctx/" + refs[i]["group"] == row["group"] == old[i]["group"], "OOF event metadata differ")
        groups[row["group"]].append(i)
    labels = oof["conditional_labels"]
    require(len(groups) == 4 and set(groups) == set(oof["folds"]) and len(current) == 2100 and set(labels) == ATTACKS,
            "Incomplete OOF cohort")
    summary = []
    for method, arms in plan["candidates"].items():
        ranked = {}
        for arm in [BASE, *arms]:
            column = f"{method}/{arm}"
            for i, row in current.items():
                baseline = old[i][method + "/full"]
                require(row[method+"/"+BASE] == baseline and row[column] in ATTACKS and
                        (row[column] == "sqli") == (baseline == "sqli"), "Changed OOF SQLi route or baseline")
            for name, ids in groups.items():
                counts, votes = type_counts(ids, current, column, refs)
                verify_type(oof["folds"][name]["methods"][method][arm], votes, labels, counts)
            counts, votes = type_counts(current, current, column, refs)
            verify_type(oof["pooled"][method][arm], votes, labels, counts)
            require((counts["obfuscated"],counts["ordinary"],counts["faults"]) == (700,1400,369), "Wrong OOF denominators")
            ranked[arm] = counts
            summary.append(dict(stage="oof_typer", method=method, arm=arm, rows=len(current), **counts, **class_summary(votes)))
        pick = oof["selected"][method]
        require(rank_arms(arms, ranked, plan["tie_order"]) == (pick["arm"], pick["status"]), "Nominations differ")
        for key in ("tp", "fp_all_base", "fp_fault"):
            require(pick["counts"][key] == ranked[pick["arm"]][key] and pick["baseline"][key] == ranked[BASE][key],
                    "Nominated candidate counts differ")
    return summary


def checked_validation(plan, oof, evaluation):
    refs = reference("validation")
    previous = csv_rows(PARENT / "validation_predictions.csv.gz", plan["prior_validation_predictions_sha256"])
    current = csv_rows(OUT / "validation_predictions.csv.gz", evaluation["predictions_sha256"])
    summary = []
    variants = defaultdict(list)
    for row in current:
        variants[row["method"]].append(row)
    expected = {f"{m}/{a}" for m,pick in oof["selected"].items() for a in (BASE,pick["arm"])}
    require(len(current) == 7200 and set(variants) == expected, "Unexpected open evaluation variants")
    for method, pick in oof["selected"].items():
        old = by_id([r for r in previous if r["method"].endswith("/" + method + "/with_journal")])
        for arm in (BASE, pick["arm"]):
            records = by_id(variants[method + "/" + arm])
            require(len(records) == 1200 and records.keys() == old.keys(), "Different open validation IDs")
            for i, row in records.items():
                prior = old[i]
                require(all(row[k] == prior[k] for k in ("target", "supported_tags", "group", "gate_prediction")) and
                        isfinite(float(row["gate_score"])) and float(row["gate_score"]) == float(prior["gate_score"]),
                        "Gate or reference differs from baseline")
                if i in refs:
                    require((refs[i]["target"],refs[i]["group"]) == (row["target"],row["group"]) and
                            set(refs[i]["supported_tags"]) == set(json.loads(row["supported_tags"])), "Wrong context target")
                require(row["type_if_flagged"] in ATTACKS and row["gate_prediction"] in {"0", "1"} and
                        row["prediction"] == (row["type_if_flagged"] if row["gate_prediction"] == "1" else "legit"),
                        "Invalid conditional or final output")
                for k in ("type_if_flagged","prediction"):
                    require((row[k] == "sqli") == (prior[k] == "sqli") and (arm != BASE or prior[k] == row[k]),
                            "SQLi routing or baseline differs by event")
            final, votes = type_counts(records, records, "prediction", refs)
            attack_ids = [i for i,r in records.items() if r["target"] != "legit"]
            conditional, _ = type_counts(attack_ids, records, "type_if_flagged", refs)
            scores = evaluation["models"][method][arm]["overall"]
            labels = scores["labels"]
            verify_populations(evaluation["models"][method][arm]["population"], records, refs, oof["conditional_labels"], labels)
            cm = [[votes[y,k] for k in labels] for y in labels]
            require(cm == scores["confusion"] and set(labels) == ATTACKS | {"legit"}, "Different five-class matrix")
            f1 = sum(2 * cm[i][i] / (sum(cm[i]) + sum(c[i] for c in cm)) for i in range(len(cm))) / len(cm)
            fp = sum(n for (y,p),n in votes.items() if y == "legit" and p != "legit")
            require(isclose(f1, scores["macro_f1"]) and isclose(fp/600, scores["gate"]["fpr"]), "Wrong F1 or FPR")
            require((final["obfuscated"],final["ordinary"],final["faults"]) == (150,300,95), "Wrong open denominators")
            summary.append(dict(stage="open_validation_final", method=method, arm=arm, rows=len(records),
                                **final, **class_summary(votes), typer_tp=conditional["tp"],
                                typer_fp_fault=conditional["fp_fault"], macro_f1=f1, normal=600, false_alarms=fp,
                                benign_called_obfuscated=votes["legit","obfuscated"]))
    return summary


def run():
    plan = load_json(OUT / "protocol.json")
    oof = load_json(OUT / "oof.json")
    require(oof["protocol_sha256"] == checksum(OUT / "protocol.json"), "Different experiment protocol")
    summary = checked_oof(plan, oof)
    evaluation = load_json(OUT / "validation.json")
    require(evaluation["protocol_sha256"] == oof["protocol_sha256"] and evaluation["selected"] == oof["selected"]
            and evaluation["oof_sha256"] == checksum(OUT / "oof.json"), "Different validation protocol or nominations")
    summary.extend(checked_validation(plan, oof, evaluation))
    for row in summary:
        pick = oof["selected"][row["method"]]
        row["selection"] = "baseline" if row["arm"] == BASE else pick["status"] if row["arm"] == pick["arm"] else "not_selected"
    columns = ["stage","method","arm","selection","rows","obfuscated","tp","ordinary","fp_all_base","faults",
               "fp_fault","typer_tp","typer_fp_fault","obfuscated_predictions","obfuscated_precision",
               "obfuscated_recall","obfuscated_f1","macro_f1","normal","false_alarms","benign_called_obfuscated"]
    with (OUT / "summary.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(summary)
    return summary


if __name__ == "__main__":
    print(f"Verified {len(run())} experiment rows")
