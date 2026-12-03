"""Publish two equivalent policy representations of each selected training event."""
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from psycopg.types.json import Jsonb

from mysql_corpus_design import pack
from mysql_policy_coverage_rule import alternate_policy, pilot_features
from mysql_policy_coverage_sampling import seed_category, select_training_seeds
from mysql_study_training_features import study_contract_key, training_contracts
from mysql_study_transfer_candidates import observation_flags
from mysql_superviz_registry import install_snapshot
from prepare_mysql_study_training import require
from register_mysql_study_training import OUT as TRAIN_DIR, VERSION as PARENT, load_training
from storage import ROOT, Storage, canonical, digest
from train_mysql_grouped import as_json


VERSION = "mysql-policy-coverage-pilot-v1"
OUT = ROOT / "data/scenarios/mysql_policy_coverage_pilot_v1"


def build_pairs(rows, contracts):
    pairs = []
    for parent in select_training_seeds(rows, contracts):
        raw = parent["input"]
        contract = contracts[study_contract_key(raw)]
        changed = dict(raw, policy=alternate_policy(raw["policy"], contract))
        require(observation_flags(raw) == (1, 1) and observation_flags(changed) == (0, 1),
                "The old parser must lose coverage while the resolved object remains present")
        for observed in (raw, changed):
            facts = pilot_features(observed, contract)
            require(facts == parent["study_features"] and facts["reference.mandate_known"] == 1
                    and facts["reference.outside_mandate"] == int(parent["target"] != "legit"),
                    "Trusted policy decision or journal facts differ from the parent")
        pairs.append((parent, dict(parent, input=changed)))
    return pairs


def rows_for_release(pairs):
    records = []
    for original, alternate in pairs:
        parent_id = original["id"]
        for encoding, row in (("original", original), ("alternate", alternate)):
            rid = parent_id if encoding == "original" else "pcov_" + digest(parent_id.encode())
            records.append(dict(id=rid, parent_id=parent_id, encoding=encoding, row=row))
    require(len(records) == len({r["id"] for r in records}) == 48, "Expected 24 matched pairs")
    return sorted(records, key=lambda r: r["id"])


def _checksum(records):
    return digest(canonical(records).encode())


def _stored(conn):
    result = []
    for r in conn.execute("""SELECT r.record_id,r.sql_text,o.template_sql,r.target,r.metadata
            FROM nirs.mysql_records r JOIN nirs.mysql_operations o USING(release_id,operation_id)
            WHERE r.release_id=%s AND r.data_role='train' ORDER BY r.record_id COLLATE "C" """, (VERSION,)):
        m = r["metadata"]
        provenance = m["policy_pilot"]
        parent = provenance["parent_id"]
        require(r["target"] == int(m["primary_class"] != "legit") and m["study_reference"]["id"] == parent,
                "Stored target or logical event ID differs")
        raw = dict(m["source_metadata"]["context"], sql=r["sql_text"], template=r["template_sql"])
        row = dict(id=parent, input=raw, target=m["primary_class"], group=m["component"],
                   supported_tags=m["supported_tags"], study_features=m["study_features"],
                   study_reference=m["study_reference"])
        result.append(dict(id=r["record_id"], **provenance, row=row))
    return result


def require_registered_pairs(store, pairs):
    expected = rows_for_release(pairs)
    with store.connect() as conn:
        spec = conn.execute("SELECT specification FROM nirs.mysql_releases WHERE release_id=%s",
                            (VERSION,)).fetchone()
        stored = _stored(conn)
    require(spec and stored == expected and _checksum(stored) == spec["specification"]["row_sha256"],
            "The registered pilot differs from the accepted pairs")
    return _checksum(stored)


def _insert(conn, records, spec, code):
    conn.execute("INSERT INTO nirs.mysql_releases(release_id,specification,code_artifact) VALUES (%s,%s,%s)",
                 (VERSION, Jsonb(spec), code))
    conn.execute("""INSERT INTO nirs.mysql_operations(release_id,operation_id,template_sql,parameter_types,provenance)
        SELECT %s,o.operation_id,o.template_sql,o.parameter_types,o.provenance FROM nirs.mysql_operations o
        WHERE o.release_id=%s AND EXISTS (SELECT 1 FROM nirs.mysql_records r WHERE r.release_id=o.release_id
        AND r.operation_id=o.operation_id AND r.data_role='train' AND r.record_id=ANY(%s))""",
                 (VERSION, PARENT, sorted({r["parent_id"] for r in records})))
    with conn.cursor() as cur:
        cur.executemany("""INSERT INTO nirs.mysql_records(release_id,record_id,source_id,domain,family,sql_text,
            sql_sha256,operation_id,parameters,parameter_origin,target,target_basis,structure_reference,data_role,metadata)
            SELECT %s,%s,r.source_id,r.domain,r.family,r.sql_text,r.sql_sha256,r.operation_id,r.parameters,
            r.parameter_origin,r.target,r.target_basis,r.structure_reference,r.data_role,
            jsonb_set(r.metadata,'{source_metadata,context,policy}',%s) || jsonb_build_object('policy_pilot',%s::jsonb)
            FROM nirs.mysql_records r WHERE r.release_id=%s AND r.data_role='train' AND r.record_id=%s""",
            [(VERSION, item["id"], Jsonb(item["row"]["input"]["policy"]),
              Jsonb(dict(parent_id=item["parent_id"], encoding=item["encoding"])), PARENT, item["parent_id"])
             for item in records])


def publish(store):
    contracts = training_contracts()
    pairs = build_pairs(load_training(store), contracts)
    records = rows_for_release(pairs)
    parent_spec = json.loads((TRAIN_DIR / "release.json").read_bytes())
    with store.connect() as conn:
        parent = conn.execute("SELECT specification FROM nirs.mysql_releases WHERE release_id=%s", (PARENT,)).fetchone()
        require(parent and parent["specification"] == parent_spec, "The parent release differs from the frozen source")
    OUT.mkdir(parents=True, exist_ok=True)
    observations = [dict(id=r["id"], input=r["row"]["input"]) for r in records]
    references = [dict(id=r["id"], parent_id=r["parent_id"], encoding=r["encoding"],
                       **{k:v for k,v in r["row"].items() if k not in ("id", "input")}) for r in records]
    archives = {name:install_snapshot(OUT / name, pack(rows)) for name,rows in
                (("observations.jsonl.gz", observations), ("references.jsonl.gz", references))}
    parents = [old for old, _ in pairs]
    counts = dict(events=len(parents), representations=len(records),
                  by_category=dict(Counter(map(seed_category, parents))),
                  by_group=dict(Counter(r["group"] for r in parents)),
                  by_policy=dict(Counter(contracts[study_contract_key(r["input"])]["rule"] for r in parents)),
                  benign_causes=dict(Counter(r["study_reference"]["cause"] for r in parents if r["target"] == "legit")))
    manifest = dict(release=VERSION, parent_release=PARENT, parent_row_sha256=parent_spec["row_sha256"],
                    roles=["train"], dialect="mysql", counts=counts, row_sha256=_checksum(records), archives=archives)
    install_snapshot(OUT / "manifest.json", as_json(manifest))
    artifacts = {name:store.register_artifact(OUT / name) for name in (*archives, "manifest.json")}
    with TemporaryDirectory() as temp:
        codes = {}
        for name in ("prepare_mysql_policy_coverage_pilot.py", "mysql_policy_coverage_rule.py",
                     "mysql_policy_coverage_sampling.py"):
            normalized = Path(temp) / name
            normalized.write_bytes((ROOT / "src" / name).read_bytes().replace(b"\r\n", b"\n"))
            codes[name] = store.register_artifact(normalized)
    spec = dict(manifest, artifacts=artifacts, code=codes)
    code = codes["prepare_mysql_policy_coverage_pilot.py"]
    with store.write() as conn:
        prior = conn.execute("SELECT specification,code_artifact FROM nirs.mysql_releases WHERE release_id=%s",
                             (VERSION,)).fetchone()
        if prior:
            require(prior["specification"] == spec and prior["code_artifact"] == code,
                    "Registered immutable pilot differs")
        else:
            _insert(conn, records, spec, code)
        require(_stored(conn) == records, "PostgreSQL round-trip failed for pilot observations or references")
    install_snapshot(OUT / "release.json", as_json(spec))
    return spec


if __name__ == "__main__":
    print(as_json(publish(Storage())["counts"]).decode())
