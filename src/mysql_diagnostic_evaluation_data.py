"""Read authenticated diagnostic inputs and scoring references in separate phases."""
import gzip
import json
from collections import Counter, defaultdict

from storage import ROOT, canonical, digest


RELEASES = ("p10", "e09", "e08_p12", "o13", "o14", "r8")
COUNTS = {"legit":228, "privilege":300, "exfiltration":300, "obfuscated":300}


def admitted_releases():
    releases = {}
    for suffix in RELEASES:
        path = ROOT / f"results/mysql_diagnostic_{suffix}_v1/admission.json"
        report = json.loads(path.read_bytes())
        spec = report["spec"]
        if (report["status"] != "admitted" or spec["roles"] != ["diagnostic"]
                or not report["isolation"]["admissible"]):
            raise ValueError("Unadmitted release in evaluation manifest")
        releases[spec["release"]] = dict(rows=spec["rows"], counts=spec["counts"],
                                         groups=spec["groups"], specification=digest(canonical(spec).encode()),
                                         observations=spec["artifacts"]["observations.jsonl.gz"],
                                         references=spec["artifacts"]["references.jsonl.gz"])
    counts = Counter()
    for spec in releases.values():
        counts.update(spec["counts"])
    if len(releases) != 6 or counts != COUNTS or sum(len(s["groups"]) for s in releases.values()) != 14:
        raise ValueError("Unexpected diagnostic cohort")
    return releases


def _check_archive(store, rows, asset):
    with gzip.open(store.get_artifact(asset), "rt", encoding="utf-8") as stream:
        for materialized, line in zip(rows, stream, strict=True):
            if canonical(materialized) != canonical(json.loads(line)):
                raise ValueError("Database rows differ from the sealed diagnostic release")


def read_observations(store, releases):
    by_release = defaultdict(list)
    with store.connect() as conn:
        conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
        saved = conn.execute("SELECT release_id,specification FROM nirs.mysql_releases WHERE release_id=ANY(%s)",
                             (list(releases),)).fetchall()
        if ({r["release_id"]:digest(canonical(r["specification"]).encode()) for r in saved}
                != {k:v["specification"] for k,v in releases.items()}):
            raise ValueError("Published and live MySQL release manifests differ")
        query = """SELECT r.release_id,r.record_id,r.sql_text,r.parameters,r.parameter_origin,
            o.template_sql,o.parameter_types,r.metadata#>'{source_metadata,context}' AS context
            FROM nirs.mysql_records r JOIN nirs.mysql_operations o USING(release_id,operation_id)
            WHERE r.release_id=ANY(%s) AND r.data_role='diagnostic'
            ORDER BY r.release_id COLLATE "C",r.record_id COLLATE "C" """
        for r in conn.execute(query, (list(releases),)):
            raw = dict(r["context"], sql=r["sql_text"], values=r["parameters"], template=r["template_sql"],
                       parameter_origin=r["parameter_origin"], parameter_contract=r["parameter_types"])
            if set(raw) & {"id", "target", "reference", "supported_tags", "witness", "family", "input"}:
                raise ValueError("Unexpected private or nested input fields")
            by_release[r["release_id"]].append(dict(id=r["record_id"], input=raw))
    for version, spec in releases.items():
        if len(by_release[version]) != spec["rows"]:
            raise ValueError("Diagnostic input membership has changed")
        _check_archive(store, by_release[version], spec["observations"])
    rows = [dict(release=version, **row) for version in sorted(releases) for row in by_release[version]]
    if len({r["id"] for r in rows}) != sum(COUNTS.values()):
        raise ValueError("Unexpected diagnostic identity count")
    return rows


def read_scoring_events(store, releases, observations):
    references = defaultdict(list)
    with store.connect() as conn:
        conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
        query = """SELECT release_id,record_id,metadata->>'primary_class' AS target,
            metadata->>'component' AS component,metadata->'diagnostic_reference' AS reference
            FROM nirs.mysql_records WHERE release_id=ANY(%s) AND data_role='diagnostic'
            ORDER BY release_id COLLATE "C",record_id COLLATE "C" """
        for r in conn.execute(query, (list(releases),)):
            references[r["release_id"]].append(dict(id=r["record_id"], group=r["component"],
                                                    target=r["target"], reference=r["reference"]))
    for version, spec in releases.items():
        _check_archive(store, references[version], spec["references"])
    ordered = [r for version in sorted(releases) for r in references[version]]
    if [r["id"] for r in ordered] != [r["id"] for r in observations]:
        raise ValueError("Prediction and reference population mismatch")
    return [dict(ref, input=obs["input"]) for obs,ref in zip(observations, ordered, strict=True)]
