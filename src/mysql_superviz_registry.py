"""Publish ID-level source assignments and audit reuse against the study's reservations."""
import csv
import gzip
import hashlib
import io
import json
import os
from collections import Counter, defaultdict
from pathlib import Path
from uuid import uuid4

from data_audit import lexical_template
from plan_mysql_family_splits import split_shape
from storage import ROOT, file_hash


SUPER = "superviz26"
OLD_CONTROLS = {"text_dev", "text_400", "operations_1200"}
ROLE_BY_PREVIOUS = {
    "train": "unselected_train_pool",
    "calibration": "historical_calibration",
    "opened_development": "open_adventureworks",
    "opened_regression": "open_ohr",
    "unused_reservoir": "unselected_reservoir",
}
FIELDS = ("id", "source", "application", "label", "previous_role", "assigned_role",
          "operation", "campaign", "component", "parameter_origin", "sql_sha", "template_sha")


def _read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _source_role(row, selected):
    if row["source"] in OLD_CONTROLS:
        if row["id"] in selected:
            raise ValueError("A historical control is marked for training")
        return "authored_regression"
    if row["source"] != SUPER:
        raise ValueError("Unknown source in the SQLi release")
    if row["id"] in selected:
        if row["previous_role"] != "train" or row["status"] != "logged_sql_control":
            raise ValueError("Selected event lies outside the historical Superviz26 training pool")
        return "train"
    try:
        return ROLE_BY_PREVIOUS[row["previous_role"]]
    except KeyError:
        raise ValueError("Unknown historical Superviz26 role") from None


def _fingerprints(rows):
    return {
        kind: {r[part+kind] for r in rows for part in ("sql_", "template_") if r[part+kind]}
        for kind in ("sha", "lex", "shape")
    }


def _overlap(selected, rows):
    selected_values = _fingerprints(selected)
    values = _fingerprints(rows)
    return dict(
        rows=len(rows), shared_ids=len({r["id"] for r in selected} & {r["id"] for r in rows}),
        shared_exact_sql=len({r["sql_sha"] for r in selected} & {r["sql_sha"] for r in rows}),
        shared_sql_or_template={k:len(v & values[k]) for k,v in selected_values.items()},
    )


def _bookstore(selected):
    directory = ROOT/"results/mysql_external_pilot"
    members = _read_csv(directory/"bookstore_members.csv")
    info = json.loads((directory/"summary.json").read_bytes())
    sql_hashes = {r["rendered_sql_sha256"] for r in members}
    templates = [info[k] for k in ("controlled_prepared_template","controlled_detector_template")]
    fingerprints = _fingerprints(selected)
    template_values = {
        "sha": {hashlib.sha256(t.encode()).hexdigest() for t in templates},
        "lex": {hashlib.sha256(lexical_template(t).encode()).hexdigest() for t in templates},
        "shape": {split_shape(t) for t in templates},
    }
    return dict(rows=len(members), shared_ids=len({r["id"] for r in selected} & {r["event_id"] for r in members}),
                shared_exact_sql=len({r["sql_sha"] for r in selected} & sql_hashes),
                shared_rendered_hashes_with_selected_sql_or_template=len(fingerprints["sha"] & sql_hashes),
                shared_pilot_template_fingerprints={k:len(v & template_values[k]) for k,v in fingerprints.items()})


def _reservations(rows, selected):
    registry = ROOT/"results/mysql_admission/independent/candidate_ids.csv"
    passport_path = ROOT/"data/scenarios/mysql_pilot/passports.json"
    contract_path = ROOT/"data/scenarios/mysql_pilot/diagnostic_reservations.json"
    diagnostic = _read_csv(registry)
    ids = {r["id"] for r in diagnostic}
    exact = {r["sql_sha"] for r in diagnostic}
    contracts=json.loads(contract_path.read_bytes())["applications"]
    apps={c["application"] for c in contracts}
    operations={c["operation"] for c in contracts}
    shapes = defaultdict(set)
    for p in json.loads(passport_path.read_bytes()):
        role = p["reservation"]
        if role in ("main_test_reserved", "diagnostic_reserved"):
            template = p["base_template"]
            shapes[role].update(split_shape(form) for form in (template,template.replace("?","1")))

    def matches(entries):
        return dict(id_rows=sum(r["id"] in ids for r in entries),
                    sql_or_template_exact_rows=sum(r["sql_sha"] in exact or r["template_sha"] in exact for r in entries),
                    reserved_contract_rows=sum(r["application"] in apps or r["operation"] in operations for r in entries),
                    **{role:sum(r["sql_shape"] in vals or r["template_shape"] in vals for r in entries)
                       for role,vals in shapes.items()})

    selected_matches=matches(selected)
    if any(selected_matches.values()):
        raise ValueError("Training selection intersects a diagnostic or held-out reservation")
    return dict(reserved_ids=len(ids), reserved_id_sources=dict(Counter(r["source"] for r in diagnostic)),
                reserved_contracts=len(contracts), reserved_shapes={role:len(v) for role,v in shapes.items()},
                selected_matches=selected_matches, all_source_matches=matches(rows),
                evidence_sha256={p.name:file_hash(p) for p in (registry,passport_path,contract_path)})


def install_snapshot(path, content):
    """Create the immutable snapshot with an atomic no-overwrite publication."""
    digest=hashlib.sha256(content).hexdigest()
    if not path.exists():
        temporary=path.with_name(path.name+"."+uuid4().hex+".tmp")
        try:
            temporary.write_bytes(content)
            try:
                if os.name=="nt":
                    os.rename(temporary,path)
                else:
                    os.link(temporary,path)
            except FileExistsError:
                pass
        finally:
            temporary.unlink(missing_ok=True)
    if file_hash(path)!=digest:
        raise ValueError("Existing source-role registry differs; create a new version")
    return digest


def write_registry(ledger, selected_ids, output, store):
    """Register every ID of the pinned parent release; return aggregate JSON metadata."""
    source_version=json.loads((ROOT/"results/multiclass_stage2/summary.json").read_bytes())["versions"]["mysql"]
    rows=sorted((r for r in ledger if r["version"]==source_version),key=lambda r:r["id"])
    ids={r["id"] for r in rows}
    selected_ids=set(selected_ids)
    if len(rows)!=53324 or len(ids)!=len(rows) or not selected_ids or not selected_ids<=ids:
        raise ValueError("Incomplete SQLi source registry or selection belongs to another release")
    selected=[r for r in rows if r["id"] in selected_ids]
    roles=Counter()
    by_app=defaultdict(Counter)
    contents=io.BytesIO()
    with gzip.GzipFile(filename="",mode="wb",fileobj=contents,mtime=0) as compressed:
        with io.TextIOWrapper(compressed,encoding="utf-8",newline="") as out:
            writer=csv.writer(out,lineterminator="\n")
            writer.writerow(FIELDS)
            for row in rows:
                role=_source_role(row,selected_ids)
                roles[role]+=1
                by_app[row["application"]][role]+=1
                writer.writerow([role if field=="assigned_role" else row[field] for field in FIELDS])
    reservations=_reservations(rows, selected)
    public_replays=[r for r in rows if r["source"]==SUPER and r["previous_role"] in ("opened_development","opened_regression")]
    overlap = {app:_overlap(selected, [r for r in public_replays if r["application"]==app])
               for app in sorted({r["application"] for r in public_replays})}
    overlap["historical_control_2080"]=_overlap(selected,[r for r in rows if r["source"] in OLD_CONTROLS])
    overlap["amnesia_bookstore"]=_bookstore(selected)
    if any(item["shared_ids"] for item in overlap.values()):
        raise ValueError("Selected training IDs belong to a separate replay")
    output=Path(output)
    output.mkdir(parents=True,exist_ok=True)
    path=output/"source_roles.csv.gz"
    checksum=install_snapshot(path,contents.getvalue())
    if store.register_artifact(path)!=checksum:
        raise ValueError("PostgreSQL artifact registration differs from source-role membership")
    return dict(role_registry_artifact=checksum, role_registry_file=path.name, role_counts=dict(roles),
                registry_rows=len(rows), source_roles_by_application={k:dict(v) for k,v in by_app.items()},
                reserved_overlap=reservations, open_overlap=overlap)
