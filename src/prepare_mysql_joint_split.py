"""Audit source exposure and freeze membership of the joint MySQL study."""
import csv
import gzip
import hashlib
import json
import io
import re
import tarfile
import zipfile
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import combinations

from data_audit import lexical_template
from import_mysql_corpus import RELEASE as CONTEXT_VERSION, verify as verify_context
from mysql_batch_reservation import load_reserved_keys, require_working_contract
from mysql_corpus_design import OUT as CONTEXT, ROLES, read_gz
from plan_mysql_family_splits import split_shape
from split_protocol import UnionFind
from storage import ROOT, Storage, canonical
from psycopg.types.json import Jsonb


OUT = ROOT / "results/mysql_joint_split"
ADMISSION = ROOT / "results/mysql_admission"
PILOT = ROOT / "results/mysql_external_pilot"
OLD_VERSION = "mysql_90b8f1726c0ed14d01cc199c43e41a80fd3c35670c7a073936d5399bfc4b1280"
VERSION = "mysql-joint-preparation-v1"
CURRENT_VERSION = "mysql-superviz-context-v2"
GROUPED_VERSION = "mysql-superviz-grouped-v3"
CONTROLLED = {"text_dev", "text_400", "operations_1200"}
LABELS = ("legit", "sqli", "obfuscated", "privilege", "exfiltration")
FLAGS = ("template", "params", "typed", "request", "policy", "actor", "technical_permission")
HASH_TYPES = ("sha", "lex", "shape")


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def file_sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path):
    opener = gzip.open if path.suffix==".gz" else open
    with opener(path, "rt", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


@lru_cache(maxsize=16384)
def signatures(text):
    return (sha(text), sha(lexical_template(text)), split_shape(text))


def db_inventory(c, ledger, *, asof_version=VERSION):
    # Include predictions in earlier deployments when the same ID and SQL survived.
    actual = c.execute("""WITH used AS (
            SELECT DISTINCT p.record_id,r.sql_sha256 FROM nirs.mysql_predictions p
        JOIN nirs.mysql_records r USING(release_id,record_id)
        JOIN nirs.mysql_checks h ON (h.release_id,h.check_id)=(p.release_id,p.check_id)
        WHERE h.created_at <= COALESCE((SELECT created_at FROM nirs.mysql_releases WHERE release_id=%s),now()))
        SELECT r.record_id,r.domain,r.source_id,r.family,r.data_role,r.operation_id,r.target,r.sql_sha256,
          encode(sha256(convert_to(o.template_sql,'UTF8')),'hex') AS template_sha,
          r.parameter_origin,r.parameters IS NOT NULL AS supplied, COALESCE(o.parameter_types <> '{}'::jsonb,false) AS typed,
          r.metadata->>'campaign' AS campaign, used.record_id IS NOT NULL AS evaluated
        FROM nirs.mysql_records r LEFT JOIN nirs.mysql_operations o USING(release_id,operation_id)
        LEFT JOIN used USING(record_id,sql_sha256) WHERE r.release_id=%s""",(asof_version,OLD_VERSION)).fetchall()
    old = {r["id"]:r for r in ledger if r["version"]==OLD_VERSION}
    if {r["record_id"] for r in actual}!=set(old):
        raise ValueError("Database and historical ID registry differ")
    for db in actual:
        r = old[db["record_id"]]
        expected = (r["application"],r["source"],r["family"],r["previous_role"],r["operation"],r["label"],
                    r["sql_sha"],r["template_sha"],r["parameter_origin"],bool(int(r["has_supplied_params"])),
                    bool(int(r["has_type_hint"])),r["campaign"])
        observed = (db["domain"],db["source_id"].split(":")[0],db["family"],db["data_role"],db["operation_id"],
                    ("legit","sqli")[db["target"]],db["sql_sha256"],db["template_sha"],db["parameter_origin"],
                    db["supplied"],db["typed"],db["campaign"] or "")
        if expected!=observed:
            raise ValueError(f"Database or source contract changed for {r['id']}")
        r["evaluated_any_release"]=bool(db["evaluated"])


class GroupGraph:
    def __init__(self):
        self.owners = {}
        self.edges = set()
        self.nodes = set()
        self.role_keys = {role:defaultdict(set) for role in ROLES}

    def attach(self, node, key, value, role=None):
        if value in ("",None):
            return
        self.nodes.add(node)
        first = self.owners.setdefault((key,value),node)
        if first!=node:
            self.edges.add(tuple(sorted((node,first))))
        if role:
            self.role_keys[role][key].add(value)

    def components(self):
        nodes=sorted(self.nodes)
        idx={node:i for i,node in enumerate(nodes)}
        uf=UnionFind(len(nodes))
        for a,b in self.edges:
            uf.union(idx[a],idx[b])
        return {node:nodes[uf.find(i)] for node,i in idx.items()}


def audit_groups(ledger, *, selected_ids=None):
    graph=GroupGraph()
    members=[]
    pins=json.loads((CONTEXT/"manifest.json").read_bytes())
    old_nodes=set()
    for r in ledger:
        node="old/"+r["component"]
        if int(r["component_seen"]):
            old_nodes.add(node)
        if selected_ids is None:
            admit = r["version"]==OLD_VERSION and r["source"] in CONTROLLED and r["status"]=="provided_sqli"
        else:
            admit = r["id"] in selected_ids
        role = "train" if admit else None
        graph.attach(node,"id",r["id"],role)
        graph.attach(node,"application",r["application"],role)
        graph.attach(node,"pair",r["pair"],role)
        for kind in HASH_TYPES:
            for field in ("sql_","template_"):
                graph.attach(node,kind,r[field+kind],role)
        if admit:
            flags = [int(r["has_"+key]) for key in ("template","supplied_params","type_hint","request","policy","actor","technical_permission")]
            members.append(dict(id=r["id"],source_version=OLD_VERSION,source=r["source"],application=r["application"],
                                role=role,label=r["label"],node=node,flags=flags))
    for role in ROLES:
        for name in ("observations","parents"):
            path=role+"/"+name+".jsonl.gz"
            if file_sha(CONTEXT/path)!=pins["sha256"][path]:
                raise ValueError("Contextual release differs from its manifest")
            for r in read_gz(CONTEXT/path):
                x=r["input"]
                node="ctx/"+r["component"]
                graph.attach(node,"application",x["application"],role)
                graph.attach(node,"id",r["id"],role)
                graph.attach(node,"id",r["reference"].get("parent_id"),role)
                graph.attach(node,"pair",r["pair"],role)
                for field in ("template","sql"):
                    for kind,value in zip(HASH_TYPES,signatures(x[field])):
                        graph.attach(node,kind,value,role)
                if name=="observations":
                    flags=[int(x.get(key) is not None) for key in ("template","values","parameter_contract","request","policy","actor_role","technical_permission")]
                    members.append(dict(id=r["id"],source_version=CONTEXT_VERSION,source="context",
                                 application=x["application"],role=role,label=r["reference"]["supported_class"],node=node,flags=flags))
    pilot=json.loads((PILOT/"summary.json").read_bytes())
    opened=read_csv(PILOT/"bookstore_members.csv")
    book="open/bookstore"
    graph.attach(book,"application",pilot["controlled_application"])
    for r in opened:
        graph.attach(book,"id",r["event_id"])
        graph.attach(book,"sha",r["rendered_sql_sha256"])
    for field in ("controlled_prepared_template","controlled_detector_template"):
        for k,v in zip(HASH_TYPES,signatures(pilot[field])):
            graph.attach(book,k,v)
    old_nodes.add(book)
    mapping=graph.components()
    exposed={mapping[node] for node in old_nodes}
    assigned={}
    for row in members:
        group=mapping[row.pop("node")]
        role=row["role"]
        if assigned.setdefault(group,role)!=role or (role!="train" and group in exposed):
            raise ValueError("Closed partition shares a component with development or another role")
        row["component"]=group
    if len(members)!=len({r["id"] for r in members}):
        raise ValueError("Repeated scored ID")
    overlaps={}
    for a,b in combinations(ROLES,2):
        overlaps[a+"/"+b]={k:len(v & graph.role_keys[b][k]) for k,v in graph.role_keys[a].items()}
        if any(overlaps[a+"/"+b].values()):
            raise ValueError("Partition overlap")
    return sorted(members,key=lambda r:r["id"]), overlaps, mapping


def report(ledger,members,mapping,overlaps):
    by_app=defaultdict(list)
    for r in ledger:
        if r["version"]==OLD_VERSION:
            by_app[r["source"],r["application"]].append(r)
    inventory=[]
    fingerprints={}
    for group,rr in by_app.items():
        fingerprints[group]=[{r[col+k] for r in rr for col in ("sql_","template_") if r[col+k]} for k in HASH_TYPES]
    for (source,app),rr in sorted(by_app.items()):
        prev=Counter(r["previous_role"] for r in rr)
        inventory.append(dict(source=source,application=app,rows=len(rr),legit=sum(r["label"]=="legit" for r in rr),
             sqli=sum(r["label"]=="sqli" for r in rr),templates=sum(int(r["has_template"]) for r in rr),
             provided=sum(r["parameter_origin"]=="provided" for r in rr),recovered=sum(r["parameter_origin"]=="recovered" for r in rr),
             absent=sum(r["parameter_origin"]=="absent" for r in rr),type_hints=sum(int(r["has_type_hint"]) for r in rr),
             policy=sum(int(r["has_policy"]) for r in rr),direct_predictions=sum(r["evaluated_any_release"] for r in rr),
             previous_roles=dict(prev),campaigns=len({r["campaign"] for r in rr if r["campaign"]}),
             groups=sorted({mapping["old/"+r["component"]] for r in rr}),
             shared_with_other_sql_apps=source_overlaps(fingerprints,(source,app)),
             eligibility="training" if source in CONTROLLED else "open_sql_and_template_control"))
    counts={}
    groups={}
    filled={}
    for role in ROLES:
        counts[role],groups[role],filled[role]={},{},{}
        for label in LABELS:
            rows=[r for r in members if r["role"]==role and r["label"]==label]
            counts[role][label]=len(rows)
            groups[role][label]=len({r["component"] for r in rows})
            filled[role][label]={k:sum(r["flags"][i] for r in rows) for i,k in enumerate(FLAGS)}
    train=[r for r in members if r["role"]=="train"]
    probe=Counter()
    for r in train:
        guessed=not bool(r["flags"][FLAGS.index("policy")])
        truth=r["label"]=="sqli"
        probe[{(True,True):"tp",(True,False):"fp",(False,True):"fn",(False,False):"tn"}[guessed,truth]]+=1
    return dict(counts=counts,groups_per_class=groups, fields_present=filled,sql_sources=inventory,
                missing_policy_rule_train={k:probe[k] for k in ("tp","fp","fn","tn")},cross_role_intersections=overlaps,
                stage="incomplete_class_coverage" if any(not v for part in counts.values() for v in part.values()) else "complete",
                missing={role:[lab for lab,n in part.items() if not n] for role,part in counts.items()})


def source_overlaps(fingerprints,source):
    result={}
    for other,keys in fingerprints.items():
        if other==source:
            continue
        shared=[len(a & b) for a,b in zip(fingerprints[source],keys)]
        if any(shared):
            result[other[1]]=dict(zip(HASH_TYPES,shared))
    return result


def attempt_sources():
    pilot=json.loads((PILOT/"summary.json").read_bytes())
    filename=next(k for k in pilot["sources"] if k.endswith(".tar.gz"))
    archive=ROOT/".local/public_sources"/filename
    result=[]
    if not archive.is_file():
        raise FileNotFoundError(f"Missing published AMNESIA archive for metadata verification: {archive}")
    if file_sha(archive)!=pilot["sources"][filename]["sha256"]:
        raise ValueError("AMNESIA archive differs")
    with tarfile.open(archive) as tar:
        for item in sorted((m for m in tar.getmembers() if m.name.endswith(".war")),key=lambda m:m.name):
            app=item.name.split("/")[-1].split("_current")[0]
            with zipfile.ZipFile(io.BytesIO(tar.extractfile(item).read())) as z:
                configured=any(b"jdbc:mysql" in z.read(p).lower() for p in z.namelist()
                               if p.lower().endswith((".xml",".jsp",".properties",".class",".java")))
            prefix="AMNESIA-Testbed/"+app+"/"+app
            counts={key:sum(1 for line in tar.extractfile(prefix+suffix) if line.strip())
                    for key,suffix in (("normal_url_file_lines","_Legit_URLs.txt"),("per_parameter_url_file_lines","_perParam_URLs.txt"))}
            result.append(dict(application=app,mysql_config=configured,**counts,
                        status="open_attempt_check" if app=="bookstore" else "attempt_check_candidate",
                        admitted_sql_events=0))
    return dict(archive_sha256=file_sha(archive),inspected=True,applications=result)


def check_recorded_exposure(c,members,store,*,asof_version=VERSION):
    closed={r["id"] for r in members if r["role"]!="train"}
    # Compare complete IDs, never a partial match to an annotated query body.
    found={}
    for table,col in (("mysql_predictions","record_id"),("predictions","observation_id"),
                      ("split_members","observation_id")):
        query=f"SELECT DISTINCT {col} AS id FROM nirs.{table} WHERE {col}=ANY(%s)"
        args=[sorted(closed)]
        if table=="mysql_predictions":
            # Later scoring of a frozen holdout must not retroactively mark it exposed.
            query+=" AND check_id IN (SELECT check_id FROM nirs.mysql_checks WHERE created_at <= COALESCE((SELECT created_at FROM nirs.mysql_releases WHERE release_id=%s),now()))"
            args.append(asof_version)
        ids=c.execute(query,args)
        found[table]=len({r["id"] for r in ids})
    llm_ids=set()
    pattern=re.compile(r"(?<![A-Za-z0-9_])(?:(?:mcv|mcp)_[a-f0-9]+|(?:sv26|sv26cd):[A-Za-z0-9_]+:[0-9]+)(?![A-Za-z0-9_])")
    requests=c.execute("""SELECT specification,request_artifact FROM nirs.llm_requests
        WHERE started_at<=COALESCE((SELECT created_at FROM nirs.mysql_releases WHERE release_id=%s),now())""",
        (asof_version,)).fetchall()
    for request in requests:
        llm_ids.update(pattern.findall(canonical(request["specification"])))
    # The registered request body may include demonstrations missing from the spec.
    for asset in {r["request_artifact"] for r in requests}:
        path=store.get_artifact(asset)
        llm_ids.update(pattern.findall(path.read_text(encoding="utf-8-sig")))
    found["llm_request_or_demo_ids"]=len(llm_ids & closed)
    if any(found.values()):
        raise ValueError(f"Closed event used earlier: {found}")
    return dict(closed_id_matches=found, llm_requests_checked=len(requests))


def prepare(store):
    ledger_path=ADMISSION/"members.csv.gz"
    pin=json.loads((PILOT/"summary.json").read_bytes())["registered_overlap"]["ledger_sha256"]
    if file_sha(ledger_path)!=pin:
        raise ValueError("Historical exposure ledger changed")
    ledger=read_csv(ledger_path)
    with store.connect() as c:
        c.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
        db_inventory(c,ledger)
        verify_context(c)
        members,overlaps,mapping=audit_groups(ledger)
        evidence=report(ledger,members,mapping,overlaps)
        evidence["registered_exposure"]=check_recorded_exposure(c,members,store)
    evidence["amnesia"]=attempt_sources()
    evidence["external_candidates"]=[
        dict(name="Superviz25",state="same_OurAirports_domain",accepted=0,
             reference="https://zenodo.org/records/21068333"),
        dict(name="Makerere",state="no_row_application_or_template",accepted=0,
             columns=["query","label"],file_id=11037871,
             reference="https://doi.org/10.7910/DVN/ABXAUK")]
    evidence["historical_rows"]=len(ledger)
    evidence["source_sha256"]={"historical_ledger":pin,"context_manifest":file_sha(CONTEXT/"manifest.json"),
                               "bookstore_members":file_sha(PILOT/"bookstore_members.csv")}
    evidence["membership_sha256"]=sha(canonical(members))
    evidence["release"]=VERSION
    return members,evidence


def membership_bytes(members):
    stream=io.BytesIO()
    with gzip.GzipFile(filename="",fileobj=stream,mode="wb",mtime=0) as compressed:
        with io.TextIOWrapper(compressed,encoding="utf-8",newline="") as out:
            w=csv.writer(out,lineterminator="\n")
            fields=("id","source_version","source","application","role","label","component")
            w.writerow([*fields,*FLAGS])
            for r in members:
                w.writerow([*(r[f] for f in fields),*r["flags"]])
    return stream.getvalue()


def create_members_table(c,members,prepared=None):
    c.execute("""CREATE TEMP TABLE joint_selection (
        id text PRIMARY KEY, source_version text NOT NULL, role text NOT NULL,
        label text NOT NULL, component text NOT NULL, prepared jsonb) ON COMMIT DROP""")
    with c.cursor().copy("COPY joint_selection (id,source_version,role,label,component,prepared) FROM STDIN") as writer:
        for r in members:
            extra = None if prepared is None else Jsonb(prepared[r["id"]])
            writer.write_row((r["id"], r["source_version"], r["role"], r["label"], r["component"], extra))


def verify_db(c,members,version=VERSION,prepared=None):
    # Check every chosen slot against the original release, including input fields,
    # the complete annotation, context features and the trusted operation contract.
    rows=c.execute("""SELECT r.record_id AS id,r.data_role AS role,r.metadata->>'primary_class' AS label,
        r.metadata->>'component' AS component,r.metadata->>'source_version' AS source_version,
        r.domain AS application,r.metadata->'prepared' AS prepared,
        (r.sql_text=s.sql_text AND r.sql_sha256=s.sql_sha256 AND r.source_id=s.source_id AND r.family=s.family
         AND r.parameters IS NOT DISTINCT FROM s.parameters AND r.parameter_origin=s.parameter_origin
         AND r.target=s.target AND r.target_basis=s.target_basis
         AND r.structure_reference IS NOT DISTINCT FROM s.structure_reference
         AND r.metadata->'source_metadata'=s.metadata AND r.metadata->>'source_operation_id'=s.operation_id
         AND r.metadata->'supported_tags'=COALESCE(s.metadata->'supported_tags',jsonb_build_array(r.metadata->>'primary_class'))
         AND op.template_sql=src.template_sql AND op.parameter_types=src.parameter_types AND op.provenance=src.provenance) AS restored
        FROM nirs.mysql_records r LEFT JOIN nirs.mysql_records s
        ON s.record_id=r.record_id AND s.release_id=r.metadata->>'source_version'
        LEFT JOIN nirs.mysql_operations op ON (op.release_id,op.operation_id)=(r.release_id,r.operation_id)
        LEFT JOIN nirs.mysql_operations src ON (src.release_id,src.operation_id)=(s.release_id,s.operation_id)
        WHERE r.release_id=%s ORDER BY r.record_id COLLATE "C" """,(version,))
    for original,actual in zip(members,rows,strict=True):
        stored=actual.pop("prepared")
        if prepared is not None and prepared[original["id"]]!=stored:
            raise ValueError(f"Prepared inputs or features differ at {original['id']}")
        if actual.pop("restored") is not True or any(original[key]!=v for key,v in actual.items()):
            raise ValueError(f"Joint membership or source fields disagree at {original['id']}")


def publish(store,members,evidence,*,version=VERSION,output=OUT,prepared=None,code_file=None,source_versions=None):
    output.mkdir(parents=True,exist_ok=True)
    compressed=membership_bytes(members)
    manifest_path=output/"members.csv.gz"
    if manifest_path.exists() and manifest_path.read_bytes()!=compressed:
        raise ValueError("Existing membership differs; create a new version")
    if not manifest_path.exists():
        manifest_path.write_bytes(compressed)
    membership_asset=store.register_artifact(manifest_path)
    spec=dict(version=version,status=evidence["stage"],eligible_for_closed_five_class_evaluation=evidence["stage"]=="complete",
              source_versions=source_versions or [CONTEXT_VERSION,OLD_VERSION],membership_artifact=membership_asset,audit=evidence)
    if version == GROUPED_VERSION:
        spec["evaluation_scope"] = evidence["question"]
    with store.connect() as c:
        known=c.execute("SELECT code_artifact FROM nirs.mysql_releases WHERE release_id=%s",(version,)).fetchone()
    code=known["code_artifact"] if known else store.register_artifact(code_file or ROOT/"src/prepare_mysql_joint_split.py")
    with store.write() as c:
        prior=c.execute("SELECT specification FROM nirs.mysql_releases WHERE release_id=%s",(version,)).fetchone()
        if prior and prior["specification"]!=spec:
            raise ValueError("Different snapshot with the same version")
        if not prior:
            create_members_table(c,members,prepared)
            c.execute("INSERT INTO nirs.mysql_releases(release_id,specification,code_artifact) VALUES(%s,%s,%s)",
                      (version,Jsonb(spec),code))
            c.execute("""INSERT INTO nirs.mysql_operations(release_id,operation_id,template_sql,parameter_types,provenance)
                SELECT DISTINCT %s,o.release_id || '/' || o.operation_id,o.template_sql,o.parameter_types,o.provenance
                FROM joint_selection m JOIN nirs.mysql_records s ON (s.release_id,s.record_id)=(m.source_version,m.id)
                JOIN nirs.mysql_operations o USING(release_id,operation_id)""",(version,))
            c.execute("""INSERT INTO nirs.mysql_records(release_id,record_id,source_id,domain,family,sql_text,
                sql_sha256,operation_id,parameters,parameter_origin,target,target_basis,structure_reference,data_role,metadata)
                SELECT %s,s.record_id,s.source_id,s.domain,s.family,s.sql_text,s.sql_sha256,s.release_id || '/' || s.operation_id,
                s.parameters,s.parameter_origin,s.target,s.target_basis,s.structure_reference,m.role,
                jsonb_build_object('primary_class',m.label,'supported_tags',COALESCE(s.metadata->'supported_tags',jsonb_build_array(m.label)),
                    'component',m.component,'source_version',s.release_id,'source_operation_id',s.operation_id,'source_metadata',s.metadata)
                || CASE WHEN m.prepared IS NULL THEN '{}'::jsonb ELSE jsonb_build_object('prepared',m.prepared) END
                FROM joint_selection m JOIN nirs.mysql_records s ON (s.release_id,s.record_id)=(m.source_version,m.id)""",(version,))
        verify_db(c,members,version,prepared)
    with store.connect() as c:
        verify_db(c,members,version,prepared)
    evidence_out=dict(evidence,db_verified_rows=len(members),membership_artifact=membership_asset)
    (output/"audit.json").write_text(json.dumps(evidence_out,ensure_ascii=False,indent=2,sort_keys=True)+"\n",encoding="utf-8",newline="\n")
    return evidence_out


def load_partition(role="train",store=None,*,version=GROUPED_VERSION):
    """Return only the specified role; return labels/group outside the model inputs."""
    if role not in ROLES:
        raise ValueError("Unknown partition")
    reserved = load_reserved_keys()
    with (store or Storage()).connect() as c:
        if not c.execute("SELECT 1 FROM nirs.mysql_releases WHERE release_id=%s",(version,)).fetchone():
            raise ValueError(f"Unknown joint release: {version}")
        rows=c.execute("""SELECT r.record_id,r.domain,r.family,r.operation_id,r.sql_text,r.parameters,r.parameter_origin,r.metadata,
                o.template_sql,o.parameter_types,o.provenance
            FROM nirs.mysql_records r JOIN nirs.mysql_operations o USING(release_id,operation_id)
            WHERE r.release_id=%s AND r.data_role=%s ORDER BY r.record_id COLLATE "C" """,(version,role))
        for r in rows:
            m=r["metadata"]
            source=m["source_metadata"]
            original=source.get("context",{})
            require_working_contract(reserved,
                {"application":r["domain"], "family":r["family"], "operation":r["operation_id"]},
                {"operation":m["source_operation_id"]}, r["provenance"], original, m, source,
                m.get("study_reference", {}), m.get("diagnostic_reference", {}), source.get("diagnostic_reference", {}))
            values,contract=r["parameters"],r["parameter_types"]
            if isinstance(values,dict):
                names=re.findall(r"[{]([A-Za-z_][A-Za-z_0-9]*)[}]",r["template_sql"])
                if set(names)!=set(values):
                    raise ValueError("Named bindings differ from the trusted template")
                contract=[dict(name=k,type=contract.get(k)) for k in names]
                values=[values[k] for k in names]
            data=dict(original,sql=r["sql_text"],template=r["template_sql"],values=values,
                      parameter_contract=contract,application=r["domain"])
            data.setdefault("operation",m["source_operation_id"])
            data.setdefault("dialect","mysql")
            data.setdefault("parameter_origin",r["parameter_origin"])
            for key in ("actor_role","policy","request","technical_permission","operation_version"):
                data.setdefault(key,None)
            result=dict(id=r["record_id"],input=data,group=m["component"],target=m["primary_class"],
                        supported_tags=m["supported_tags"])
            if "prepared" in m:
                details=m["prepared"]["bindings"]
                data.update(values=details["values"],parameter_contract=details["parameter_contract"],
                            parameter_origin=details["origin"],parameter_status=details["status"],
                            parameter_slot_status=details["slot_status"],parameter_supplied=details["supplied"])
                result["features"]=m["prepared"]["features"]
            yield result


if __name__=="__main__":
    store=Storage()
    result=publish(store,*prepare(store))
    print(json.dumps({k:result[k] for k in ("release","stage","counts","db_verified_rows","missing")},indent=2))
