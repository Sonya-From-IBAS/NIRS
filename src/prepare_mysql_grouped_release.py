"""Freeze a within-application, operation-held-out MySQL multiclass experiment."""
import argparse
import csv
import gzip
import io
import json
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory

from psycopg.types.json import Jsonb

from mysql_corpus_design import ROLES, read_gz
from mysql_superviz_registry import install_snapshot, _reservations
from prepare_mysql_joint_split import (
    ADMISSION, CONTEXT, CONTEXT_VERSION, CURRENT_VERSION, FLAGS, GROUPED_VERSION,
    HASH_TYPES, LABELS, OLD_VERSION, PILOT, ROOT, Storage, canonical, check_recorded_exposure,
    db_inventory, file_sha, publish, read_csv, sha, signatures, verify_context, verify_db,
)
from mysql_batch_reservation import load_reserved_keys, require_working_contract
from prepare_mysql_superviz_release import prepare_inputs
from superviz_grouped_sampling import select_grouped
from superviz_grouped_replacements import fresh_operation_events


OUT = ROOT / "results/mysql_grouped_split"
FRESH_VERSION = "mysql-superviz-grouped-source-v1"
PUBLIC_FIELDS = ("id", "anchor_id", "source", "version", "role", "application", "label", "operation",
                 "campaign", "previous_role", "sql_sha", "sql_lex", "sql_shape", "template_sha",
                 "template_lex", "template_shape", "status", "evaluated_in_db", "source_member", "source_row")
PUBLIC_FLAGS = ("template", "supplied_params", "type_hint", "request", "policy", "actor", "technical_permission")


def register_public_manifest(store, rows):
    buffer = io.BytesIO()
    with gzip.GzipFile(filename="", fileobj=buffer, mode="wb", mtime=0) as compressed:
        with io.TextIOWrapper(compressed, encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=PUBLIC_FIELDS, extrasaction="ignore", lineterminator="\n")
            writer.writeheader()
            writer.writerows(sorted(rows, key=lambda row: row["id"]))
    path = OUT / "superviz_members.csv.gz"
    OUT.mkdir(parents=True, exist_ok=True)
    checksum = install_snapshot(path, buffer.getvalue())
    if store.register_artifact(path) != checksum:
        raise ValueError("Source membership differs from the frozen registry")
    return checksum


def original_members(store):
    with store.connect() as c:
        spec = c.execute("SELECT specification FROM nirs.mysql_releases WHERE release_id=%s",
                         (CURRENT_VERSION,)).fetchone()["specification"]
    path = store.get_artifact(spec["membership_artifact"])
    context, public = [], set()
    for r in read_csv(path):
        if r["source"] == "context":
            context.append({**{k:r[k] for k in ("id","source_version","source","application","role","label","component")},
                            "flags":[int(r[k]) for k in FLAGS]})
        elif r["source"] == "superviz26":
            public.add(r["id"])
        else:
            raise ValueError("Unrecognised source in the preceding frozen release")
    if (len(context), len(public)) != (6000, 1400):
        raise ValueError("Preceding release changed")
    return context, public, spec["membership_artifact"]


def operation_templates(connection, anchors):
    rows = connection.execute("""SELECT DISTINCT o.operation_id, o.template_sql
        FROM nirs.mysql_records r JOIN nirs.mysql_operations o USING (release_id,operation_id)
        WHERE r.release_id=%s AND r.record_id=ANY(%s)""", (OLD_VERSION, sorted(anchors)))
    return {r["operation_id"]: r["template_sql"] for r in rows}


def context_fingerprints():
    keys = set()
    for role in ROLES:
        for table in ("observations","parents"):
            for r in read_gz(CONTEXT / role / (table+".jsonl.gz")):
                for field in ("sql","template"):
                    keys.update(zip(HASH_TYPES, signatures(r["input"][field])))
    return keys


def publish_new_events(store, replacements, anchors, source_info):
    if not replacements:
        return
    content = [(r["id"], r["sql_sha"], anchor) for anchor,r in sorted(replacements.items())]
    source_code = {}
    with TemporaryDirectory() as temp_dir:
        for name in ("superviz_fresh_controls.py", "superviz_grouped_replacements.py"):
            path = Path(temp_dir) / name
            path.write_bytes((ROOT / "src" / name).read_bytes().replace(b"\r\n", b"\n"))
            source_code[name] = store.register_artifact(path)
    spec = dict(version=FRESH_VERSION, dialect="mysql", source="superviz26",
                lineage=source_info, code_artifacts=source_code, rows=len(content), content_sha256=sha(canonical(content)))
    asset = source_code["superviz_grouped_replacements.py"]
    source_ids = {}
    with store.write() as c:
        old = c.execute("SELECT specification FROM nirs.mysql_releases WHERE release_id=%s",
                        (FRESH_VERSION,)).fetchone()
        if old is not None and old["specification"] != spec:
            raise ValueError("Fresh source release already has different membership")
        for app, member in sorted({(r["application"],r["source_member"]) for r in replacements.values()}):
            provenance = dict(dataset="Superviz26", doi="10.5281/zenodo.21068333", member=member,
                              application=app, dialect="mysql", archive_tail_sha256=source_info["central_directory_tail_sha256"])
            sid = f"superviz26:{app}:"+sha(canonical(provenance))
            source_ids[app, member] = sid
            c.execute("INSERT INTO nirs.mysql_sources(source_id,provenance) VALUES (%s,%s) ON CONFLICT DO NOTHING",
                      (sid, Jsonb(provenance)))
            if c.execute("SELECT provenance FROM nirs.mysql_sources WHERE source_id=%s",(sid,)).fetchone()["provenance"] != provenance:
                raise ValueError("Fresh source provenance differs")
        if old is None:
            c.execute("INSERT INTO nirs.mysql_releases(release_id,specification,code_artifact) VALUES(%s,%s,%s)",
                      (FRESH_VERSION, Jsonb(spec), asset))
            c.execute("""INSERT INTO nirs.mysql_operations
                SELECT %s,o.operation_id,o.template_sql,o.parameter_types,o.provenance
                FROM nirs.mysql_operations o WHERE o.release_id=%s AND o.operation_id=ANY(%s)""",
                      (FRESH_VERSION, OLD_VERSION, sorted({anchors[i]["operation"] for i in replacements})))
            for anchor,r in sorted(replacements.items()):
                metadata = dict(archive_member=r["source_member"], row=r["source_row"],
                                campaign=r["campaign"], technique=r["source_attack_technique"],
                                source_label=r["source_label"], source_template_id=r["source_template_id"],
                                statement_type=r["source_statement_type"], allocation_anchor=anchor)
                c.execute("""INSERT INTO nirs.mysql_records
                    (release_id, record_id, source_id, domain, family, sql_text, sql_sha256, operation_id,
                     parameters, parameter_origin, target, target_basis, structure_reference, data_role, metadata)
                    SELECT %s,%s,%s,s.domain,s.family,%s,%s,s.operation_id,NULL,'absent',
                           s.target,'author_campaign',NULL,'fresh_public_event',%s
                    FROM nirs.mysql_records s WHERE s.release_id=%s AND s.record_id=%s""",
                          (FRESH_VERSION, r["id"], source_ids[r["application"],r["source_member"]],
                           r["sql"], r["sql_sha"], Jsonb(metadata), OLD_VERSION, anchor))
        observed = c.execute("""SELECT record_id, sql_sha256, encode(sha256(convert_to(sql_text,'UTF8')),'hex') AS digest,
                                metadata->>'allocation_anchor' AS anchor FROM nirs.mysql_records WHERE release_id=%s""",
                             (FRESH_VERSION,)).fetchall()
        if sorted((r["record_id"],r["sql_sha256"],r["anchor"]) for r in observed) != sorted(content):
            raise ValueError("Fresh source membership failed PostgreSQL verification")
        if any(r["sql_sha256"] != r["digest"] for r in observed):
            raise ValueError("Fresh source SQL fingerprint differs")


def audit_boundaries(members, public):
    reserved = load_reserved_keys()
    keys = {p:defaultdict(set) for p in ROLES}
    for r in members:
        require_working_contract(reserved, r)
        side=keys[r["role"]]
        side["id"].add(r["id"])
        side["component"].add(r["component"])
    for part in ROLES:
        k = keys[part]
        for table in ("observations", "parents"):
            for r in read_gz(CONTEXT / part / (table+".jsonl.gz")):
                require_working_contract(reserved, r, r["input"], r["reference"])
                k["id"].add(r["id"])
                if r["reference"].get("parent_id"):
                    k["id"].add(r["reference"]["parent_id"])
                k["pair"].add(r["pair"])
                k["context_application"].add(r["input"]["application"])
                for field in ("sql","template"):
                    for kind,value in zip(HASH_TYPES,signatures(r["input"][field])):
                        k[kind].add(value)
    for r in public:
        require_working_contract(reserved, r)
        k=keys[r["role"]]
        k["operation"].add((r["application"],r["operation"]))
        if r["campaign"]:
            k["campaign"].add((r["application"],r["campaign"]))
        for kind in HASH_TYPES:
            k[kind].update((r["sql_"+kind],r["template_"+kind]))
    overlaps = {a+"/"+b: {k:len(keys[a][k] & keys[b][k]) for k in sorted(keys[a].keys()|keys[b].keys())}
                for a,b in combinations(ROLES,2)}
    if any(n for counts in overlaps.values() for n in counts.values()):
        raise ValueError(f"Overlap in grouped release: {overlaps}")
    return overlaps


def historical_train_overlap(ledger, public):
    def keys(rows):
        groups = defaultdict(set)
        for r in rows:
            groups["id"].add(r["id"])
            groups["operation"].add((r["application"],r["operation"]))
            if r["campaign"]:
                groups["campaign"].add((r["application"],r["campaign"]))
            for kind in HASH_TYPES:
                groups[kind].update((r["sql_"+kind],r["template_"+kind]))
        return groups
    old = [r for r in ledger if r["version"]==OLD_VERSION and r["source"]=="superviz26" and r["previous_role"]=="train"]
    previous = keys(old)
    heldout = keys([r for r in public if r["role"]!="train"])
    overlaps = {k:len(v & heldout[k]) for k,v in previous.items()}
    if any(overlaps.values()):
        raise ValueError(f"Overlap with previous Superviz26 training data: {overlaps}")
    return dict(training_rows=len(old), intersections=overlaps)


def assemble(ledger, assignments, groups, context, replacements):
    public, members = [], list(context)
    campaigns_by_op = defaultdict(set)
    for r in ledger:
        if r["source"] == "superviz26" and r["label"] == "sqli":
            campaigns_by_op[(r["application"],r["operation"])].add(r["campaign"])
    for original in ledger:
        anchor = original["id"]
        if anchor not in assignments:
            continue
        part = assignments[anchor]
        row = dict(original, anchor_id=anchor, role=part, source_member="", source_row="")
        if anchor in replacements:
            fresh = replacements[anchor]
            if part == "train":
                raise ValueError("Fresh holdout observation was assigned to training")
            if fresh["application"] != original["application"] or fresh["source_label"] != int(original["label"] == "sqli"):
                raise ValueError("Archive application or author label differs from the allocated event")
            if fresh["label"] == "sqli" and fresh["campaign"] not in campaigns_by_op[(original["application"],original["operation"])]:
                raise ValueError("Fresh attack campaign is not tied to its allocated operation")
            if fresh.get("operation",original["operation"]) != original["operation"] or fresh.get("label",original["label"]) != original["label"]:
                raise ValueError("Fresh event changed its allocated operation or source label")
            if sha(fresh["sql"]) != fresh["sql_sha"]:
                raise ValueError("Fresh observation has inconsistent SQL hash")
            row.update({k:fresh[k] for k in ("id","sql_sha","sql_shape","sql_lex","campaign","source_member","source_row")})
            row.update(version=FRESH_VERSION, previous_role="fresh_public_event", evaluated_in_db="0")
        public.append(row)
        members.append(dict(id=row["id"], source_version=row["version"], source="superviz26",
                            application=row["application"], role=part, label=row["label"], component=groups[anchor],
                            flags=[int(row["has_"+k]) for k in PUBLIC_FLAGS]))
    if len(public) != len(assignments) or len({r["id"] for r in members}) != len(members):
        raise ValueError("Repeated or missing observation")
    matches = {part:defaultdict(Counter) for part in ROLES}
    for r in public:
        matches[r["role"]][r["label"]][(r["application"],r["operation"])] += 1
    for part,n in zip(ROLES,(700,150,150)):
        box = matches[part]
        if box["sqli"] != box["legit"] or sum(box["sqli"].values()) != n:
            raise ValueError("Public classes must match on every operation")
    return sorted(members, key=lambda r:r["id"]), public


def build(store):
    ledger_path = ADMISSION / "members.csv.gz"
    pin = json.loads((PILOT / "summary.json").read_bytes())["registered_overlap"]["ledger_sha256"]
    if file_sha(ledger_path) != pin:
        raise ValueError("Historical source registry changed")
    ledger = read_csv(ledger_path)
    context, old_train, prior_manifest = original_members(store)
    history_path = OUT/"historical_conflicts.json"
    if not history_path.exists():
        from audit_superviz_historical_labels import audit
        audit(history_path)
    history_check = json.loads(history_path.read_bytes())
    if history_check["ledger_sha256"] != pin or history_check["prior_membership_sha256"] != prior_manifest:
        raise ValueError("Source label audit refers to a different historical release")
    exclusions = context_fingerprints()
    exclusions.update(("sha", s) for s in history_check["conflicting_sql_sha256"])
    with store.connect() as c:
        c.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
        db_inventory(c, ledger, asof_version=GROUPED_VERSION)
        verify_context(c)
        assignments, groups, sampling = select_grouped(ledger, old_train_ids=old_train, excluded_fingerprints=exclusions)
        anchors = {r["id"]:r for r in ledger if assignments.get(r["id"]) in ("validation","test")}
        templates = operation_templates(c, anchors)
    replacements, source_info = fresh_operation_events(list(anchors.values()), ledger, templates, assignments)
    known_hashes = {r["sql_sha"] for r in ledger}
    fresh_hashes = {r["sql_sha"] for r in replacements.values()}
    if len(fresh_hashes) != len(replacements) or fresh_hashes & known_hashes:
        raise ValueError("A fresh event duplicates an earlier SQL")
    members, public = assemble(ledger, assignments, groups, context, replacements)
    overlaps = audit_boundaries(members, public)
    previous_training = historical_train_overlap(ledger, public)
    reserved = _reservations(public, public)
    publish_new_events(store, replacements, anchors, source_info)
    with store.connect() as c:
        c.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
        exposure = check_recorded_exposure(c, members, store, asof_version=GROUPED_VERSION)
        prepared, bindings = prepare_inputs(c, members)
    counts = {p:{k:sum(r["role"]==p and r["label"]==k for r in members) for k in LABELS} for p in ROLES}
    old_operations = {r["operation"] for r in ledger if r["id"] in old_train}
    prior = {}
    for part in ROLES:
        part_rows = [r for r in public if r["role"]==part]
        prior[part] = dict(roles_by_label={k:dict(Counter(r["previous_role"] for r in part_rows if r["label"]==k))
                                           for k in ("sqli","legit")},
                           v2_training_ids=sum(r["id"] in old_train for r in part_rows),
                           v2_training_operations=len({r["operation"] for r in part_rows} & old_operations),
                           operations=len({r["operation"] for r in part_rows}),
                           groups=len({groups[r["anchor_id"]] for r in part_rows}),
                           campaigns=len({(r["application"],r["campaign"]) for r in part_rows if r["campaign"]}))
    if any(prior[p]["v2_training_ids"] or prior[p]["v2_training_operations"] for p in ROLES if p!="train"):
        raise ValueError("Held-out public events reuse earlier v2 training IDs or operations")
    asset = register_public_manifest(store, public)
    sources = sorted({r["source_version"] for r in members})
    evidence = dict(release=GROUPED_VERSION, stage="complete", dialect="mysql", counts=counts, bindings=bindings,
                    question="held-out operations and campaigns within familiar Superviz26 applications",
                    independent_application_test=False, source_versions=sources, cross_role_intersections=overlaps,
                    membership_sha256=sha(canonical(members)), historical_registry_sha256=pin,
                    previous_membership_artifact=prior_manifest, public_membership_artifact=asset,
                    historical_conflict_artifact=store.register_artifact(history_path),
                    prior_exposure=prior, historical_train_overlap=previous_training,
                    registered_exposure=exposure, reservations=reserved,
                    public_sampling=sampling, fresh_source=source_info)
    return publish(store, members, evidence, version=GROUPED_VERSION, output=OUT, prepared=prepared,
                   source_versions=sources, code_file=ROOT / "src/prepare_mysql_grouped_release.py")


def verify_published(store):
    with store.connect() as c:
        c.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
        release = c.execute("SELECT specification FROM nirs.mysql_releases WHERE release_id=%s",
                            (GROUPED_VERSION,)).fetchone()
        if not release:
            raise ValueError("No frozen grouped release")
        spec = release["specification"]
        evidence = spec["audit"]
        for name, asset in (("members.csv.gz",spec["membership_artifact"]),
                            ("superviz_members.csv.gz",evidence["public_membership_artifact"]),
                            ("historical_conflicts.json",evidence["historical_conflict_artifact"])):
            if file_sha(OUT/name) != asset or file_sha(store.get_artifact(asset)) != asset:
                raise ValueError(f"Different or missing frozen manifest: {name}")
        members = []
        for row in read_csv(OUT/"members.csv.gz"):
            flags = [int(row.pop(k)) for k in FLAGS]
            members.append(dict(row, flags=flags))
        if evidence["membership_sha256"] != sha(canonical(members)):
            raise ValueError("Frozen membership does not match registered specification")
        public = read_csv(OUT/"superviz_members.csv.gz")
        if evidence["cross_role_intersections"] != audit_boundaries(members, public):
            raise ValueError("Registered partition boundaries differ")
        prepared, bindings = prepare_inputs(c, members)
        if bindings != evidence["bindings"]:
            raise ValueError("Feature matrices or parameter provenance differ")
        verify_db(c,members,GROUPED_VERSION,prepared)
    expected = dict(evidence, db_verified_rows=len(members), membership_artifact=spec["membership_artifact"])
    if json.loads((OUT/"audit.json").read_bytes()) != expected:
        raise ValueError("Local and PostgreSQL audit reports disagree")
    return expected


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="Verify the frozen sources, features, roles and database records")
    result = (verify_published if parser.parse_args().verify else build)(Storage())
    print(json.dumps({key:result[key] for key in ("release","counts","db_verified_rows","prior_exposure")}, indent=2))
