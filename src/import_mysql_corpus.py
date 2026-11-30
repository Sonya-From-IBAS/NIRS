"""Publish the contextual multiclass release in the existing PostgreSQL research registry."""
import json
from collections import Counter

from psycopg.types.json import Jsonb

from mysql_corpus_design import OUT, ROLES, ROOT, digest, load_json, read_gz
from storage import Storage, canonical


SOURCE = "synthetic-mysql-context-v1"
RELEASE = "mysql-context-corpus-v1"
SRC = ROOT.parents[1] / "src"


def release_files():
    manifest = load_json(OUT/"manifest.json")
    extra = load_json(OUT/"feature_manifest.json")
    if extra["corpus_manifest_sha256"] != digest((OUT/"manifest.json").read_bytes()):
        raise ValueError("Feature version does not match the corpus")
    hashes = {**manifest["sha256"], **extra["sha256"]}
    hashes.update({"design/"+r+".jsonl.gz":v for r,v in manifest["design_sha256"].items()})
    for path in ("manifest.json","feature_manifest.json","design/sha256.json"):
        hashes[path] = digest((OUT/path).read_bytes())
    for path,sha in hashes.items():
        if digest((OUT/path).read_bytes()) != sha:
            raise ValueError(f"Corpus artifact changed: {path}")
    return hashes


def inputs_and_features(role):
    base = OUT/role
    sql = {r["id"]:r for r in read_gz(base/"features.jsonl.gz")}
    context = {r["id"]:r["values"] for r in read_gz(base/"context_features.jsonl.gz")}
    rows = read_gz(base/"observations.jsonl.gz")
    if not set(sql)==set(context)=={r["id"] for r in rows}:
        raise ValueError("Feature membership differs")
    for row in rows:
        yield row, dict(structural=sql[row["id"]]["structural"], binding_count=sql[row["id"]]["binding_count"],
                        integer_bindings=sql[row["id"]]["integer_bindings"],context=context[row["id"]])


def tables():
    operations, observations = {}, []
    for role in ROLES:
        for row,features in inputs_and_features(role):
            x = row["input"]
            template = x["template"]
            identity = {k:x[k] for k in ("application","operation","operation_version","template","parameter_contract")}
            op = "op_"+digest(canonical(identity).encode())
            operations[op] = (RELEASE,op,template,Jsonb(x["parameter_contract"]),
                              Jsonb({k:identity[k] for k in ("application","operation","operation_version")}))
            target = row["reference"]["supported_class"]
            metadata = dict(primary_class=target, supported_tags=row["reference"]["supported_tags"],
                            observation={k:v for k,v in row.items() if k not in ("id","role","family","input")},
                            context={k:v for k,v in x.items() if k not in ("sql","template","parameter_contract","values")},
                            features=features)
            observations.append((RELEASE,row["id"],SOURCE,x["application"],row["family"],x["sql"],
                digest(x["sql"].encode()),op,Jsonb(x["values"]),"provided",int(target!="legit"),
                "controlled_intent",None,role,Jsonb(metadata)))
    return operations, observations


def restore(connection, role):
    if role not in ROLES:
        raise ValueError("Unknown corpus partition")
    records = connection.execute("""SELECT r.record_id,r.domain,r.family,r.sql_text,r.sql_sha256,
        r.parameters,r.target,r.metadata,o.template_sql,o.parameter_types FROM nirs.mysql_records r
        JOIN nirs.mysql_operations o USING(release_id,operation_id)
        WHERE r.release_id=%s AND r.data_role=%s ORDER BY r.record_id""",(RELEASE,role))
    for r in records:
        meta = r["metadata"]
        x = dict(meta["context"],sql=r["sql_text"],template=r["template_sql"],
                 parameter_contract=r["parameter_types"],values=r["parameters"])
        ref = meta["observation"]["reference"]
        if (x["application"]!=r["domain"] or meta["primary_class"]!=ref["supported_class"]
                or meta["supported_tags"]!=ref["supported_tags"] or r["target"]!=int(meta["primary_class"]!="legit")
                or digest(x["sql"].encode())!=r["sql_sha256"]):
            raise ValueError("Persisted observation and annotation disagree")
        yield dict(meta["observation"],id=r["record_id"],role=role,family=r["family"],input=x),meta["features"]


def load_db_rows(role="train", store=None):
    with (store or Storage()).connect() as connection:
        for row, features in restore(connection,role):
            yield dict(id=row["id"],input=row["input"],group=row["component"],features=features,
                       target=row["reference"]["supported_class"], supported_tags=row["reference"]["supported_tags"])


def verify(connection):
    counts = {}
    for role in ROLES:
        by_class=Counter()
        for expected,actual in zip(inputs_and_features(role),restore(connection,role),strict=True):
            if expected != actual:
                raise ValueError(f"PostgreSQL roundtrip differs for {expected[0]['id']}")
            by_class[actual[0]["reference"]["supported_class"]] += 1
        counts[role]=dict(by_class)
    if counts!=load_json(OUT/"manifest.json")["rows_by_class"]:
        raise ValueError("Persisted class counts differ")
    return counts


def ingest(store):
    hashes = release_files()
    spec = dict(version=RELEASE, source=SOURCE, primary_class_path="metadata.primary_class",
                target_scope="auxiliary_binary", artifacts=hashes, rows=6000, dialect="mysql-8.4")
    with store.connect() as c:
        previous = c.execute("SELECT specification FROM nirs.mysql_releases WHERE release_id=%s",(RELEASE,)).fetchone()
    if previous:
        if previous["specification"]!=spec:
            raise ValueError("Release ID already registered with different contents")
    else:
        for path,checksum in hashes.items():
            if store.register_artifact(OUT/path)!=checksum:
                raise ValueError("Artifact snapshot differs")
        code = store.register_artifact(SRC/"prepare_mysql_corpus.py")
        operations, observations = tables()
        with store.write() as c:
            existing=c.execute("SELECT specification FROM nirs.mysql_releases WHERE release_id=%s",(RELEASE,)).fetchone()
            if existing and existing["specification"]!=spec:
                raise ValueError("Concurrent publication differs")
            if not existing:
                c.execute("INSERT INTO nirs.mysql_releases(release_id,specification,code_artifact) VALUES (%s,%s,%s)",
                          (RELEASE,Jsonb(spec),code))
                c.execute("INSERT INTO nirs.mysql_sources VALUES(%s,%s) ON CONFLICT DO NOTHING",
                          (SOURCE,Jsonb(dict(kind="controlled_application_context",design="2ac5d7c"))))
                store._copy(c,"mysql_operations",["release_id","operation_id","template_sql","parameter_types","provenance"],
                            list(operations.values()))
                store._copy(c,"mysql_records",["release_id","record_id","source_id","domain","family","sql_text","sql_sha256",
                            "operation_id","parameters","parameter_origin","target","target_basis","structure_reference",
                            "data_role","metadata"],observations)
                verify(c)
    # Read again in a separate transaction, using the published artifact store.
    for checksum in hashes.values():
        if digest(store.get_artifact(checksum).read_bytes())!=checksum:
            raise ValueError("Unrecoverable corpus artifact")
    with store.connect() as c:
        counts=verify(c)
    return dict(release=RELEASE,roundtrip_rows=sum(sum(v.values()) for v in counts.values()),rows_by_class=counts,
                verified_artifacts=len(hashes), full_observation_and_features_roundtrip=True)


if __name__=="__main__":
    print(json.dumps(ingest(Storage()),indent=2))
