"""Reproduce the two exact published Superviz26 comparison slices from registered IDs."""
import csv
import gzip
import hashlib
import io
from pathlib import Path

from mysql_superviz_registry import install_snapshot
from storage import ROOT, Storage, canonical


DIRECTORY = ROOT / "results/mysql_superviz_split"
FILENAME = "historical_replays.csv.gz"
RELEASE = "mysql_90b8f1726c0ed14d01cc199c43e41a80fd3c35670c7a073936d5399bfc4b1280"
# Each hash is the existing check specification's record_ids field, computed on
# the ordered JSON array of original record IDs. Model predictions are not inputs.
SLICES = {
    "open_adventureworks": (
        "AdventureWorks", 4865, "mysql_check_962e2527f632ca1b8fc3270d1158cb029a375a42ebb69a9910fe49520fbc1475",
        "3a65dbe792d9dabfc7b8d5b32cd00e29d803cdb67921a239ceb74a7d3f78f7e0"),
    "open_ohr": (
        "OHR", 8454, "mysql_check_14adc9286221a9a447b3411cae2afefe04d3e6e45e4db9655d70db41add1566d",
        "527033f46e6bde0d5800fab83e13487ff0fdfafb63dc1e96ce0fec6fcce46cb5"),
}
COMPARISON_MODELS = {
    "historical_SVC", "context_LinearSVC", "context_LogisticRegression", "parameter_LinearSVC",
    "parameter_LogisticRegression", "semantic_LinearSVC", "semantic_LogisticRegression",
    "text_LinearSVC", "text_LogisticRegression",
}


def _validate(role, ids):
    domain, count, _, expected = SLICES[role]
    distinct = frozenset(ids)
    if (len(ids) != count or len(distinct) != count
            or any(not oid.startswith(f"sv26:{domain}:") for oid in distinct)
            or hashlib.sha256(canonical(sorted(distinct)).encode()).hexdigest() != expected):
        raise ValueError(f"Historical record IDs differ from the published comparison for {domain}")
    return distinct


def historical_ids(role, directory=DIRECTORY):
    if role not in SLICES:
        raise ValueError(f"No historical Superviz26 comparison for {role}")
    with gzip.open(Path(directory)/FILENAME, "rt", encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ["id","role"]:
            raise ValueError("Invalid comparison membership header")
        by_role = {r:[] for r in SLICES}
        for r in reader:
            if r["role"] not in by_role:
                raise ValueError("Unexpected historical comparison role")
            by_role[r["role"]].append(r["id"])
    return {name:_validate(name, ids) for name,ids in by_role.items()}[role]


def export_historical_ids(store, directory=DIRECTORY):
    directory = Path(directory)
    with gzip.open(directory/"source_roles.csv.gz", "rt", encoding="utf-8", newline="") as stream:
        pools = {role:set() for role in SLICES}
        for r in csv.DictReader(stream):
            if r["assigned_role"] in pools:
                pools[r["assigned_role"]].add(r["id"])
    selected = {}
    with store.connect() as c:
        c.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
        for role,(domain, _, anchor, digest) in SLICES.items():
            checks = c.execute("""SELECT check_id,model_name,specification->>'record_ids' AS digest
                FROM nirs.mysql_checks WHERE release_id=%s AND suite=%s AND model_name=ANY(%s)""",
                               (RELEASE,domain,sorted(COMPARISON_MODELS))).fetchall()
            if ({r["model_name"] for r in checks} != COMPARISON_MODELS or len(checks)!=len(COMPARISON_MODELS)
                    or not any(r["check_id"]==anchor and r["model_name"]=="text_LogisticRegression" for r in checks)):
                raise ValueError(f"Historical comparison runs missing for {domain}")
            for check in checks:
                if check["digest"] != digest:
                    raise ValueError(f"Historical {domain} runs have different membership specifications")
                rows=c.execute("SELECT record_id FROM nirs.mysql_predictions WHERE release_id=%s AND check_id=%s",
                               (RELEASE,check["check_id"]))
                ids=_validate(role,[r["record_id"] for r in rows])
                if not ids<=pools[role]:
                    raise ValueError("Historical comparison row falls outside its opened source pool")
                if check["check_id"]==anchor:
                    selected[role]=ids
    data=io.BytesIO()
    with gzip.GzipFile(filename="",fileobj=data,mode="wb",mtime=0) as compressed:
        with io.TextIOWrapper(compressed,encoding="utf-8",newline="") as stream:
            writer=csv.writer(stream,lineterminator="\n")
            writer.writerow(("id","role"))
            for role,ids in sorted(selected.items()):
                writer.writerows((oid,role) for oid in sorted(ids))
    path = directory/FILENAME
    checksum = install_snapshot(path,data.getvalue())
    if store.register_artifact(path) != checksum:
        raise ValueError("Registered comparison artifact differs from its manifest")
    return {role:len(historical_ids(role,directory)) for role in SLICES}


if __name__=="__main__":
    print(export_historical_ids(Storage()))
