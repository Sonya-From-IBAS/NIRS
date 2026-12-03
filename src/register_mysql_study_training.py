"""Publish and round-trip the five-class, training-only journal release in PostgreSQL."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from psycopg.types.json import Jsonb

from mysql_corpus_design import read_gz
from mysql_study_training_features import study_contract_key, study_features, training_contracts
from mysql_superviz_registry import install_snapshot
from prepare_mysql_joint_split import load_partition
from prepare_mysql_study_training import OUT, require
from storage import ROOT, Storage, canonical, digest
from train_mysql_grouped import VERSION as PARENT, as_json


VERSION = "mysql-reference-study-train-v1"
SYNTHETIC_SOURCE = "mysql-reference-context-train-v1"
PUBLIC_DOMAINS = {"ourairports", "sakila"}


def training_material(store):
    manifest = json.loads((OUT / "manifest.json").read_bytes())
    for name, sha in manifest["sha256"].items():
        require(digest((OUT / name).read_bytes()) == sha, f"Corrupt training artifact {name}")
    contexts = {r["id"]:r["input"] for r in read_gz(OUT / "observations.jsonl.gz")}
    refs = {r["source_id"]:r for r in read_gz(OUT / "references.jsonl.gz")}
    require(len(contexts) == len(refs) == 4200 and set(contexts) == {r["id"] for r in refs.values()},
            "Context observations and quota slots differ")
    contracts, selection = training_contracts(), []
    for old in load_partition("train", store, version=PARENT):
        source_id = old["id"]
        ref = refs.get(source_id)
        if ref is None:
            require(old["input"]["application"].lower() in PUBLIC_DOMAINS and old["target"] in {"legit","sqli"},
                    "Unrecognised public event")
            rid, raw = source_id, old["input"]
            ref = dict(id=rid, source_id=source_id, input_source_id=source_id, role="train", availability="absent")
        else:
            rid = ref["id"]
            raw = contexts[rid]
            require(old["group"] == "ctx/" + ref["group"] and old["target"] == ref["target"]
                    and set(old["supported_tags"]) == set(ref["supported_tags"])
                    and all(old["input"][k] == raw[k] for k in ("sql","template","values","parameter_contract","application")),
                    "Context does not match the registered historical quota slot")
        facts = study_features(raw, contracts.get(study_contract_key(raw)))
        selection.append(dict(id=rid, input=raw, target=old["target"], group=old["group"],
                              supported_tags=old["supported_tags"], study_reference=ref, study_features=facts))
    require(len(selection) == len({r["id"] for r in selection}) == 5600 and
            set(refs) <= {r["study_reference"]["source_id"] for r in selection}, "Incomplete training membership")
    return sorted(selection, key=lambda row: row["id"])


def _read(connection):
    rows = connection.execute("""SELECT r.record_id,r.sql_text,r.target,r.metadata,o.template_sql
        FROM nirs.mysql_records r JOIN nirs.mysql_operations o USING(release_id,operation_id)
        WHERE r.release_id=%s AND r.data_role='train' ORDER BY r.record_id COLLATE "C" """, (VERSION,))
    result = []
    for r in rows:
        m = r["metadata"]
        require(r["target"] == int(m["primary_class"] != "legit"), "Stored gate and class disagree")
        raw = dict(m["source_metadata"]["context"], sql=r["sql_text"], template=r["template_sql"])
        result.append(dict(id=r["record_id"], input=raw, target=m["primary_class"], group=m["component"],
                           supported_tags=m["supported_tags"], study_reference=m["study_reference"],
                           study_features=m["study_features"]))
    return result


def _checksum(rows):
    return digest("\n".join(digest(canonical(row).encode()) for row in rows).encode())


def load_training(store=None):
    """Return only this release's training rows, with reference metadata outside the raw input."""
    with (store or Storage()).connect() as conn:
        spec = conn.execute("SELECT specification FROM nirs.mysql_releases WHERE release_id=%s", (VERSION,)).fetchone()
        if not spec:
            raise ValueError(f"Missing training release {VERSION}")
        rows = _read(conn)
        require(_checksum(rows) == spec["specification"]["row_sha256"], "Stored training inputs or references changed")
        return rows


def _insert(conn, selection, spec, code_artifact):
    conn.execute("INSERT INTO nirs.mysql_releases(release_id,specification,code_artifact) VALUES (%s,%s,%s)",
                 (VERSION, Jsonb(spec), code_artifact))
    conn.execute("INSERT INTO nirs.mysql_sources(source_id,provenance) VALUES (%s,%s)",
                 (SYNTHETIC_SOURCE, Jsonb(dict(version=VERSION, origin="controlled_application_observations",
                                              contextual_manifest=spec["artifacts"]["manifest.json"]))))
    conn.execute("""INSERT INTO nirs.mysql_operations(release_id,operation_id,template_sql,parameter_types,provenance)
        SELECT %s,o.operation_id,o.template_sql,o.parameter_types,o.provenance FROM nirs.mysql_operations o
        WHERE o.release_id=%s AND EXISTS (SELECT 1 FROM nirs.mysql_records r WHERE r.release_id=o.release_id
        AND r.operation_id=o.operation_id AND r.data_role='train')""", (VERSION, PARENT))
    conn.execute("""CREATE TEMP TABLE study_selection
        (id text PRIMARY KEY, source_id text UNIQUE NOT NULL, context jsonb NOT NULL,
         reference jsonb NOT NULL, features jsonb NOT NULL) ON COMMIT DROP""")
    with conn.cursor().copy("COPY study_selection (id,source_id,context,reference,features) FROM STDIN") as copy:
        for row in selection:
            context = {k:v for k,v in row["input"].items() if k not in ("sql","template")}
            ref = row["study_reference"]
            copy.write_row((row["id"], ref["source_id"], Jsonb(context), Jsonb(ref), Jsonb(row["study_features"])))
    conn.execute("""INSERT INTO nirs.mysql_records(release_id,record_id,source_id,domain,family,sql_text,sql_sha256,
        operation_id,parameters,parameter_origin,target,target_basis,structure_reference,data_role,metadata)
        SELECT %s,s.id,CASE WHEN s.id=s.source_id THEN r.source_id ELSE %s END,r.domain,r.family,r.sql_text,r.sql_sha256,
        r.operation_id,r.parameters,r.parameter_origin,r.target,r.target_basis,r.structure_reference,'train',
        (r.metadata - 'source_metadata') || jsonb_build_object('source_metadata',jsonb_build_object('context',s.context),
            'study_reference',s.reference,'study_features',s.features,'study_parent_release',r.release_id)
        FROM study_selection s JOIN nirs.mysql_records r ON r.record_id=s.source_id
        WHERE r.release_id=%s AND r.data_role='train'""", (VERSION, SYNTHETIC_SOURCE, PARENT))


def publish(store):
    selection = training_material(store)
    artifacts = {name:store.register_artifact(OUT / name) for name in
                 ("assignments.jsonl.gz","observations.jsonl.gz","references.jsonl.gz","manifest.json")}
    with TemporaryDirectory() as tmp:
        codes = {}
        for name in ("register_mysql_study_training.py","prepare_mysql_study_training.py","mysql_study_training_features.py"):
            normalized = Path(tmp) / name
            normalized.write_bytes((ROOT / "src" / name).read_bytes().replace(b"\r\n", b"\n"))
            codes[name] = store.register_artifact(normalized)
    spec = dict(release=VERSION, parent_release=PARENT, roles=["train"], dialect="mysql", rows=len(selection),
                row_sha256=_checksum(selection), artifacts=artifacts, code=codes)
    with store.write() as conn:
        prior = conn.execute("SELECT specification,code_artifact FROM nirs.mysql_releases WHERE release_id=%s", (VERSION,)).fetchone()
        code = codes["register_mysql_study_training.py"]
        if prior:
            require(prior["specification"] == spec and prior["code_artifact"] == code,
                    "The registered immutable training release differs")
        else:
            _insert(conn, selection, spec, code)
        counts = conn.execute("""SELECT data_role,count(*) AS n FROM nirs.mysql_records
            WHERE release_id=%s GROUP BY data_role""", (VERSION,)).fetchall()
        require(counts == [{"data_role":"train","n":5600}] and _read(conn) == selection,
                "Registered input, feature, label or group failed round-trip")
    install_snapshot(OUT / "release.json", as_json(spec))
    return spec


if __name__ == "__main__":
    print(as_json(publish(Storage())).decode("utf-8"))
