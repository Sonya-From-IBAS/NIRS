"""Prepare blinded review cards and verify labels for the AdventureWorks holdout.

The corpus is treated as text. No example is executed. Only IDs, decisions
and checksums are needed in Git to reproduce the private review export.
"""
import argparse
from collections import defaultdict
import csv
import gzip
import json

from storage import ROOT, digest


LOCAL = ROOT / ".local" / "mysql_sql_only_v2"
REVIEW = ROOT / "results" / "mysql_sql_only_v2_transfer"
REGISTRY = ROOT / "results" / "mysql_superviz_split" / "source_roles.csv.gz"
ADMISSION = ROOT / "results" / "mysql_admission" / "members.csv.gz"
SOURCE = ROOT / ".local" / "superviz26" / "AdventureWorks.json"
SALT = "v2-app-holdout-before-fitting-v1"


def rank(value):
    return digest((SALT + "/" + value).encode())


def candidate_rows():
    with gzip.open(REGISTRY, "rt", encoding="utf-8-sig") as file:
        registry = [r for r in csv.DictReader(file) if r["application"].lower() == "adventureworks"
                    and r["source"] == "superviz26"]
    source = json.loads(SOURCE.read_bytes())
    by_id = {f'sv26:AdventureWorks:{r["row"]}': r for r in source["samples"]}
    if source["audit"]["member"] != "superviz26-full/AdventureWorks.csv":
        raise ValueError("Unexpected archive member")
    groups = defaultdict(lambda: defaultdict(list))
    for r in registry:
        allowed = {"sqli": "unselected_reservoir", "legit": "open_adventureworks"}
        if r["assigned_role"] != allowed.get(r["label"]):
            continue
        raw = by_id[r["id"]]
        if (digest(raw["sql"].encode()) != r["sql_sha"] or raw["domain"] != "AdventureWorks"
                or int(r["label"] == "sqli") != raw["label"] or r["operation"] != raw["domain"] + ":" + raw["template"]):
            raise ValueError(f'Legacy source mismatch at {r["id"]}')
        groups[r["operation"]][r["label"]].append((r, raw))
    operations = sorted((g for g,v in groups.items() if set(v) == {"sqli", "legit"}), key=rank)[:16]
    chosen = [min(groups[g][label], key=lambda pair: rank(pair[0]["id"]))
              for g in operations for label in ("sqli", "legit")]
    original_ids = {row["id"] for row, _ in chosen}
    with gzip.open(ADMISSION, "rt", encoding="utf-8-sig") as file:
        admitted = {r["id"]: r for r in csv.DictReader(file) if r["id"] in original_ids}
    for r, _ in chosen:
        original = admitted[r["id"]]
        if (original["status"] != "logged_sql_control" or original["sql_sha"] != r["sql_sha"]
                or original["template_sha"] != r["template_sha"] or original["source"] != "superviz26"):
            raise ValueError(f'Unconfirmed MySQL log provenance at {r["id"]}')
        r["historical_evaluated_in_db"] = original["evaluated_in_db"]
    return sorted(chosen, key=lambda pair: rank(pair[0]["sql_sha"]))


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--cards", action="store_true")
    args = cli.parse_args()
    chosen = candidate_rows()
    if args.cards:
        write_rows(LOCAL / "app_review_cards.jsonl", ({"key": r["sql_sha"], "text": raw["sql"]} for r, raw in chosen))
        print("Prepared blind cards:", len(chosen))
        return
    expected = {r["sql_sha"] for r, _ in chosen}
    votes = []
    for name in ("app_review_a.json", "app_review_b.json"):
        vote = json.loads((REVIEW / name).read_bytes())
        if set(vote) != expected or any(v["label"] not in ("legit","sqli","uncertain") or not v["basis"].strip()
                                         for v in vote.values()):
            raise ValueError("Incomplete independent review: " + name)
        votes.append(vote)
    accepted = []
    for r, raw in chosen:
        key = r["sql_sha"]
        a,b = [v[key] for v in votes]
        if a["label"] == b["label"] == r["label"]:
            accepted.append(dict(sql_text=raw["sql"], sql_sha256=key, sql_class=r["label"], obfuscated=None,
                                 source="superviz26_app_holdout", source_id=r["id"],
                                 group_id="heldout_app/AdventureWorks", split="transfer",
                                 evidence=dict(application="AdventureWorks", operation=r["operation"],
                                               template_sha256=r["template_sha"], archive_role=r["assigned_role"],
                                               source_label=r["label"], source_member="superviz26-full/AdventureWorks.csv",
                                               historical_evaluated_in_db=r["historical_evaluated_in_db"],
                                               reviewer_a=a["basis"],reviewer_b=b["basis"],
                                               previously_studied_application=True)))
    write_rows(LOCAL / "transfer_public.jsonl", accepted)
    print("Source and both votes agree:",len(accepted),"of",len(chosen))


if __name__ == "__main__":
    main()
