"""Verify exact historical SQL labels against all rows of four pinned source members."""
import json
from collections import Counter, defaultdict
from pathlib import Path

from mysql_superviz_registry import install_snapshot
from prepare_mysql_joint_split import ADMISSION, OLD_VERSION, ROOT, file_sha, read_csv, sha
from superviz_fresh_controls import LOCAL, SIZE, TAIL_SHA256, member_rows
from superviz_grouped_sampling import APPLICATIONS, select_grouped


OUT = ROOT / "results/mysql_grouped_split/historical_conflicts.json"
V2 = ROOT / "results/mysql_superviz_split/members.csv.gz"


def audit(destination=OUT):
    from prepare_mysql_grouped_release import context_fingerprints

    ledger_path = ADMISSION/"members.csv.gz"
    ledger = read_csv(ledger_path)
    history = {r["id"]:r for r in ledger if r["version"]==OLD_VERSION and r["source"]=="superviz26"
               and r["application"] in APPLICATIONS}
    if len(history)!=25733:
        raise ValueError("Unexpected historical comparison membership")
    previous = {r["id"] for r in read_csv(V2) if r["source"]=="superviz26"}
    original, _, _ = select_grouped(history.values(),old_train_ids=previous,excluded_fingerprints=context_fingerprints())
    verified, source_texts = set(), {}
    cache_pins = {}
    for app in APPLICATIONS:
        cache = LOCAL/(app+".json")
        cache_pins[app] = file_sha(cache)
        for r in json.loads(cache.read_bytes())["samples"]:
            oid = f"sv26:{app}:{r['row']}"
            if oid not in history:
                continue
            expected = history[oid]
            digest = sha(r["sql"])
            y = str(r["label"])
            if (oid in verified or r["domain"]!=app or digest!=expected["sql_sha"] or
                y!=str(int(expected["label"]=="sqli")) or app+":"+r["template"]!=expected["operation"] or
                (r["campaign"] or "")!=expected["campaign"]):
                raise ValueError(f"Cached historical source differs at {oid}")
            verified.add(oid)
            source_texts[r["sql"]] = digest
    if verified != set(history):
        raise ValueError("Missing original source text for a historical candidate")
    observed = defaultdict(set)
    members = {}
    for app in APPLICATIONS:
        for phase in ("cd", "full"):
            totals = Counter()
            with member_rows(app, phase) as (rows, member):
                sql_column = rows.fieldnames.index("full_query")
                label_column = rows.fieldnames.index("label")
                for row in rows.reader:
                    label = row[label_column]
                    if label not in ("0","1"):
                        raise ValueError("Unexpected source class")
                    totals[label] += 1
                    digest = source_texts.get(row[sql_column])
                    if digest is not None:
                        observed[digest].add(label)
                members[member.filename] = dict(crc32=f"{member.CRC:08x}", uncompressed_bytes=member.file_size,
                                                rows_by_label=dict(totals))
            print(member.filename,sum(totals.values()),flush=True)
    if any(str(int(r["label"]=="sqli")) not in observed[r["sql_sha"]] for r in history.values()):
        raise ValueError("A historical label could not be confirmed in the published source")
    conflicts = {digest for digest,labels in observed.items() if len(labels)>1}
    affected = {part:dict(Counter(history[oid]["label"] for oid,p in original.items()
                                  if p==part and history[oid]["sql_sha"] in conflicts))
                for part in ("train","validation","test")}
    info = dict(doi="10.5281/zenodo.21068333", archive_bytes=SIZE, central_directory_tail_sha256=TAIL_SHA256,
                ledger_sha256=file_sha(ledger_path), prior_membership_sha256=file_sha(V2), cache_sha256=cache_pins,
                members=members, candidate_ids=len(history), candidate_sql_digests=len(observed),
                conflicting_sql_sha256=sorted(conflicts), original_anchors_affected=affected)
    destination = Path(destination)
    destination.parent.mkdir(exist_ok=True,parents=True)
    install_snapshot(destination,(json.dumps(info,indent=2,sort_keys=True)+"\n").encode())
    return info


if __name__=="__main__":
    report = audit()
    print("Conflicting historical SQL:",len(report["conflicting_sql_sha256"]),report["original_anchors_affected"])
