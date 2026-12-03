"""Publish the journal study development validation and verify its raw inputs on readback."""
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from psycopg.types.json import Jsonb

from mysql_corpus_design import read_gz
from mysql_study_training_features import study_contract_key
from mysql_study_validation_features import validation_contracts, validation_features
from mysql_superviz_registry import install_snapshot
from prepare_mysql_joint_split import load_partition
from prepare_mysql_study_training import require
from prepare_mysql_study_validation import OUT, VERSION as CONTEXT_SOURCE
from register_mysql_study_training import PARENT, PUBLIC_DOMAINS, VERSION as TRAIN, _checksum, load_training
from storage import ROOT, Storage, canonical, digest
from train_mysql_grouped import as_json


VERSION = "mysql-reference-study-validation-v1"


def validation_material(store):
    manifest = json.loads((OUT / "manifest.json").read_bytes())
    for name, sha in manifest["sha256"].items():
        require(digest((OUT / name).read_bytes()) == sha, f"Corrupt validation artifact {name}")
    observations = read_gz(OUT / "observations.jsonl.gz")
    refs = {r["id"]:r for r in read_gz(OUT / "references.jsonl.gz")}
    require(len(observations) == len(refs) == 900 and {r["id"] for r in observations} == set(refs),
            "Validation observations and references differ")
    contracts, selection = validation_contracts(), []
    for event in observations:
        rid, raw = event["id"], event["input"]
        ref = refs[rid]
        facts = validation_features(raw, contracts[study_contract_key(raw)])
        require(facts["reference.mandate_known"] and facts["reference.outside_mandate"] == (ref["target"] != "legit")
                and ref["role"] == "validation", "Context validation policy or assigned role differs")
        selection.append(dict(id=rid, input=raw, target=ref["target"], group=ref["group"],
                              supported_tags=ref["supported_tags"], study_reference=ref, study_features=facts))
    for row in load_partition("validation", store, version=PARENT):
        raw = row["input"]
        if raw["application"].lower() in PUBLIC_DOMAINS:
            ref = dict(id=row["id"], role="validation", source_id=row["id"], input_source_id=row["id"], availability="absent")
            selection.append({k:row[k] for k in ("id","input","target","group","supported_tags")}
                             | dict(study_reference=ref, study_features=validation_features(raw, None)))
    require(len({r["id"] for r in selection}) == 1200 and Counter(r["target"] for r in selection) ==
            {"legit":600, "sqli":150, "privilege":150, "exfiltration":150, "obfuscated":150},
            "Unexpected validation class counts or duplicate IDs")
    return sorted(selection, key=lambda row: row["id"])


def _read(conn):
    result = []
    rows = conn.execute("""SELECT r.record_id,r.sql_text,r.target,r.metadata,o.template_sql
        FROM nirs.mysql_records r JOIN nirs.mysql_operations o USING(release_id,operation_id)
        WHERE r.release_id=%s AND r.data_role='validation' ORDER BY r.record_id COLLATE "C" """, (VERSION,))
    for row in rows:
        m = row["metadata"]
        require(row["target"] == int(m["primary_class"] != "legit"), "Stored gate and class disagree")
        raw = dict(m["source_metadata"]["context"], sql=row["sql_text"], template=row["template_sql"])
        result.append(dict(id=row["record_id"], input=raw, group=m["component"], target=m["primary_class"],
                           supported_tags=m["supported_tags"], study_reference=m["study_reference"], study_features=m["study_features"]))
    return result


def load_validation(store=None):
    with (store or Storage()).connect() as conn:
        saved = conn.execute("SELECT specification FROM nirs.mysql_releases WHERE release_id=%s", (VERSION,)).fetchone()
        require(saved is not None, f"Missing validation release {VERSION}")
        rows = _read(conn)
        require(_checksum(rows) == saved["specification"]["row_sha256"], "Stored validation inputs or references changed")
        return rows


def _insert(conn, rows, spec, code):
    conn.execute("INSERT INTO nirs.mysql_releases(release_id,specification,code_artifact) VALUES (%s,%s,%s)",
                 (VERSION, Jsonb(spec), code))
    conn.execute("INSERT INTO nirs.mysql_sources(source_id,provenance) VALUES (%s,%s)",
                 (CONTEXT_SOURCE, Jsonb(dict(version=VERSION, origin="controlled_application_observations",
                                             manifest=spec["artifacts"]["manifest.json"]))))
    public = [r for r in rows if r["input"]["application"].lower() in PUBLIC_DOMAINS]
    original = conn.execute("""SELECT * FROM nirs.mysql_records WHERE release_id=%s AND
        data_role='validation' AND record_id=ANY(%s)""", (PARENT, [r["id"] for r in public])).fetchall()
    parents = {r["record_id"]:r for r in original}
    require(len(public) == len(parents) == 300, "Historical public membership differs")
    conn.execute("""INSERT INTO nirs.mysql_operations
        SELECT %s,operation_id,template_sql,parameter_types,provenance FROM nirs.mysql_operations
        WHERE release_id=%s AND operation_id=ANY(%s)""", (VERSION,PARENT,sorted({r["operation_id"] for r in original})))
    ops, records = {}, []
    for r in rows:
        rid, raw = r["id"], r["input"]
        ref = r["study_reference"]
        context = {k:v for k,v in raw.items() if k not in ("sql","template")}
        parent = parents.get(rid)
        if parent:
            op, family, source = parent["operation_id"], parent["family"], parent["source_id"]
            values, origin, basis = parent["parameters"], parent["parameter_origin"], parent["target_basis"]
            structure = parent["structure_reference"]
            metadata = dict(parent["metadata"], study_parent_release=PARENT)
        else:
            family, source = ref["family"], CONTEXT_SOURCE
            op = "vop_" + digest(canonical([raw["application"],raw["operation"],raw["operation_version"],
                                             raw["template"],raw["parameter_contract"]]).encode())
            ops[op] = (VERSION,op,raw["template"],Jsonb(raw["parameter_contract"]),
                       Jsonb(dict(application=raw["application"],operation=raw["operation"],version=raw["operation_version"])))
            values, origin, basis, structure = raw["values"], "provided", "controlled_intent", None
            metadata = dict(source_operation_id=raw["operation"])
        metadata.update(source_metadata={"context":context}, component=r["group"], primary_class=r["target"],
                        supported_tags=r["supported_tags"], study_reference=ref, study_features=r["study_features"])
        records.append((VERSION,rid,source,raw["application"],family,raw["sql"],digest(raw["sql"].encode()),op,
                        None if values is None else Jsonb(values),origin,int(r["target"]!="legit"),basis,structure,
                        "validation",Jsonb(metadata)))
    Storage._copy(conn,"mysql_operations",["release_id","operation_id","template_sql","parameter_types","provenance"],
                  list(ops.values()))
    Storage._copy(conn,"mysql_records",["release_id","record_id","source_id","domain","family","sql_text","sql_sha256",
                  "operation_id","parameters","parameter_origin","target","target_basis","structure_reference","data_role","metadata"],records)


def publish(store):
    from check_mysql_study_validation_split import check_boundaries
    rows = validation_material(store)
    boundary = check_boundaries(store, load_training(store), rows)
    artifacts = {name:store.register_artifact(OUT / name) for name in
                 ("assignments.jsonl.gz","observations.jsonl.gz","references.jsonl.gz","registry.jsonl.gz","manifest.json")}
    with TemporaryDirectory() as tmp:
        codes = {}
        for name in ("register_mysql_study_validation.py","prepare_mysql_study_validation.py",
                     "mysql_study_validation_features.py","check_mysql_study_validation_split.py"):
            normalized = Path(tmp) / name
            normalized.write_bytes((ROOT / "src" / name).read_bytes().replace(b"\r\n", b"\n"))
            codes[name] = store.register_artifact(normalized)
    spec = dict(release=VERSION, training_release=TRAIN, public_parent_release=PARENT, roles=["validation"],
                dialect="mysql", rows=len(rows), row_sha256=_checksum(rows), artifacts=artifacts, code=codes, boundary=boundary)
    code = codes["register_mysql_study_validation.py"]
    with store.write() as conn:
        conn.execute("SELECT pg_advisory_xact_lock(hashtextextended(%s,0))", (VERSION,))
        prior = conn.execute("SELECT specification,code_artifact FROM nirs.mysql_releases WHERE release_id=%s",
                             (VERSION,)).fetchone()
        if prior:
            require(prior["specification"] == spec and prior["code_artifact"] == code,
                    "The registered validation release differs")
        else:
            _insert(conn, rows, spec, code)
        total = conn.execute("SELECT count(*) AS n FROM nirs.mysql_records WHERE release_id=%s", (VERSION,)).fetchone()["n"]
        require(total == 1200 and _read(conn) == rows, "Validation release failed round-trip")
    install_snapshot(OUT / "release.json", as_json(spec))
    return spec


if __name__ == "__main__":
    report = publish(Storage())
    print(report["release"], report["rows"], report["row_sha256"])
