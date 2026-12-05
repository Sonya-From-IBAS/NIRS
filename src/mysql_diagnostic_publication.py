"""Publish a verified, isolated diagnostic group and reproduce its admission from storage."""
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

from psycopg.types.json import Jsonb

from mysql_corpus_design import pack
from mysql_superviz_registry import install_snapshot
from storage import ROOT, Storage, canonical, digest, file_hash
from train_mysql_grouped import as_json


RESERVATION = ROOT / "results/mysql_admission/independent/reservation.json"


@dataclass(frozen=True)
class Allocation:
    source: str
    attack_class: str
    pairs: int
    additional_classes: tuple[str, ...] = ()

    def class_counts(self):
        labels = ("legit", self.attack_class, *self.additional_classes)
        if type(self.pairs) is not int or self.pairs < 1 or len(set(labels)) != len(labels):
            raise ValueError("Invalid diagnostic allocation counts or repeated class")
        return dict.fromkeys(labels, self.pairs)


@dataclass(frozen=True)
class ContextAllocation:
    source: str
    base_label: str
    legitimate: int
    violations: int
    obfuscated: int

    def class_counts(self):
        counts = {"legit":self.legitimate, self.base_label:self.violations, "obfuscated":self.obfuscated}
        if self.base_label not in {"privilege", "exfiltration"} or any(type(v) is not int or v < 1 for v in counts.values()):
            raise ValueError("Invalid contextual study allocation")
        return counts


@dataclass(frozen=True)
class DiagnosticBatch:
    version: str
    allocations: dict[str, Allocation | ContextAllocation]
    design: Path
    output: Path
    entrypoint: str
    code_files: tuple[str, ...]
    data_files: tuple[Path, ...] = ()


@dataclass(frozen=True)
class DiagnosticGroup:
    version: str
    source: str
    family: str
    attack_class: str
    design: Path
    output: Path
    entrypoint: str
    code_files: tuple[str, ...]
    data_files: tuple[Path, ...] = ()

    @property
    def allocations(self):
        return {self.family: Allocation(self.source, self.attack_class, 6)}


def _insert(group, conn, events, spec, code):
    conn.execute("INSERT INTO nirs.mysql_releases(release_id,specification,code_artifact) VALUES(%s,%s,%s)",
                 (group.version, Jsonb(spec), code))
    for allocation in group.allocations.values():
        conn.execute("INSERT INTO nirs.mysql_sources(source_id,provenance) VALUES(%s,%s)",
                     (allocation.source, Jsonb(dict(release=group.version, origin="synthetic_application_scenario",
                                             design_sha256=spec["design_sha256"]))))
    operations, records = {}, []
    for event in events:
        raw, ref = event["input"], event["reference"]
        binding = raw["parameter_contract"]
        operation_key = [raw["operation"], raw["operation_version"], raw["template"], binding]
        family = ref["family"]
        op = family.lower() + "op_" + digest(canonical(operation_key).encode())
        provenance = dict(application=raw["application"], operation=raw["operation"], version=raw["operation_version"],
                          family=ref["family"], form=ref["form"])
        operations[op] = (group.version, op, raw["template"], Jsonb(binding), Jsonb(provenance))
        context = {k:v for k,v in raw.items() if k not in ("sql", "template", "values", "parameter_contract")}
        metadata = dict(primary_class=event["target"], component=event["group"], supported_tags=ref["supported_tags"],
                        source_operation_id=raw["operation"], source_metadata={"context":context}, diagnostic_reference=ref)
        records.append((group.version, event["id"], group.allocations[family].source, raw["application"], family, raw["sql"],
                        digest(raw["sql"].encode()), op, Jsonb(raw["values"]), raw["parameter_origin"],
                        int(event["target"] != "legit"), "controlled_intent", "diagnostic", Jsonb(metadata)))
    Storage._copy(conn, "mysql_operations", ["release_id","operation_id","template_sql","parameter_types","provenance"],
                  list(operations.values()))
    Storage._copy(conn, "mysql_records", ["release_id","record_id","source_id","domain","family","sql_text","sql_sha256",
        "operation_id","parameters","parameter_origin","target","target_basis","data_role","metadata"], records)


def _roundtrip(group, conn, events):
    rows = conn.execute("""SELECT r.*,o.template_sql,o.parameter_types,o.provenance FROM nirs.mysql_records r
        JOIN nirs.mysql_operations o USING(release_id,operation_id) WHERE r.release_id=%s
        ORDER BY r.record_id COLLATE "C" """, (group.version,)).fetchall()
    if len(rows) != len(events):
        raise ValueError("Diagnostic membership count differs")
    for row, event in zip(rows, events, strict=True):
        m, prov = row["metadata"], row["provenance"]
        raw = dict(m["source_metadata"]["context"], sql=row["sql_text"], values=row["parameters"],
                   template=row["template_sql"], parameter_contract=row["parameter_types"])
        restored = dict(id=row["record_id"], input=raw, target=m["primary_class"], group=m["component"],
                        reference=m["diagnostic_reference"])
        if (restored != event or row["data_role"] != "diagnostic" or row["source_id"] != group.allocations[row["family"]].source
                or row["domain"] != raw["application"] or row["family"] != event["reference"]["family"]
                or row["sql_sha256"] != digest(raw["sql"].encode()) or row["parameter_origin"] != raw["parameter_origin"]
                or row["target_basis"] != "controlled_intent" or row["target"] != int(event["target"] != "legit")
                or m["supported_tags"] != event["reference"]["supported_tags"]
                or m["source_operation_id"] != raw["operation"]
                or prov != dict(application=raw["application"], operation=raw["operation"],
                                version=raw["operation_version"], family=row["family"], form=event["reference"]["form"])):
            raise ValueError("Stored diagnostic event or provenance differs from the verified source")


def _archives(group, store, events, evidence, isolation, witnesses=()):
    with TemporaryDirectory() as temp:
        sources = Path(temp)
        inputs = [dict(id=r["id"], input=r["input"]) for r in events]
        refs = [{k:v for k,v in r.items() if k != "input"} for r in events]
        for name, rows in (("observations.jsonl.gz", inputs), ("references.jsonl.gz", refs)):
            (sources / name).write_bytes(pack(rows))
        if witnesses:
            (sources / "reference_witnesses.jsonl.gz").write_bytes(pack(witnesses))
        (sources / "reference_audit.json").write_bytes(as_json(evidence))
        (sources / "isolation_audit.json").write_bytes(as_json(isolation))
        for name in (*group.code_files, group.entrypoint):
            (sources / name).write_bytes((ROOT / "src" / name).read_bytes().replace(b"\r\n", b"\n"))
        artifacts = {p.name:store.register_artifact(p) for p in sorted(sources.iterdir())}
    artifacts[group.design.name] = store.register_artifact(group.design)
    for path in group.data_files:
        if path.name in artifacts:
            raise ValueError(f"Duplicate diagnostic artifact name: {path.name}")
        artifacts[path.name] = store.register_artifact(path)
    return artifacts


def _existing_report(group, store, events, evidence, witnesses=()):
    with store.connect() as conn:
        prior = conn.execute("SELECT specification,code_artifact FROM nirs.mysql_releases WHERE release_id=%s",
                             (group.version,)).fetchone()
        if not prior:
            return None
        spec = prior["specification"]
        if (spec["row_sha256"] != digest(canonical(events).encode()) or spec["design_sha256"] != file_hash(group.design)
                or any(spec["artifacts"].get(p.name) != file_hash(p) for p in group.data_files)
                or (witnesses and spec["artifacts"].get("reference_witnesses.jsonl.gz") != digest(pack(witnesses)))
                or prior["code_artifact"] != spec["artifacts"][group.entrypoint]
                or spec["reference_audit_sha256"] != digest(as_json(evidence))):
            raise ValueError("Existing diagnostic release differs from the verified events")
        _roundtrip(group, conn, events)
        paths = {}
        for name, checksum in spec["artifacts"].items():
            saved = conn.execute("SELECT status,relative_path FROM nirs.artifacts WHERE artifact_id=%s",
                                 (checksum,)).fetchone()
            if not saved or saved["status"] != "ready":
                raise ValueError(f"Unregistered diagnostic artifact: {name}")
            path = store.artifact_path(saved["relative_path"])
            if file_hash(path) != checksum:
                raise ValueError(f"Corrupt diagnostic artifact: {name}")
            paths[name] = path
        isolation = json.loads(paths["isolation_audit.json"].read_bytes())
        if (not isolation["admissible"] or digest(as_json(isolation)) != spec["isolation_audit_sha256"]
                or json.loads(paths["reference_audit.json"].read_bytes()) != evidence
                or conn.execute("SELECT 1 FROM nirs.mysql_active_release WHERE release_id=%s", (group.version,)).fetchone()):
            raise ValueError("Invalid recorded admission decision or active release")
    goals = json.loads(RESERVATION.read_bytes())["target_per_class"]
    report = dict(status="admitted", admitted=len(events), spec=spec, evidence=evidence, isolation=isolation,
                  release_contribution={label:spec["counts"].get(label, 0) for label in goals})
    install_snapshot(group.output / "admission.json", as_json(report))
    return report


def publish_group(group, events, verify_events, audit_isolation, store=None):
    return publish_verified(group, events, verify_events(events), audit_isolation, store)


def _allocated_counts(allocations, events):
    if {r["reference"]["family"] for r in events} != set(allocations):
        raise ValueError("Admission does not cover the reserved families")
    if len({r["group"] for r in events}) != len(allocations):
        raise ValueError("Each reserved family must have its own diagnostic group")
    if len({r["id"] for r in events}) != len(events):
        raise ValueError("Duplicate diagnostic event ID")
    counts = Counter()
    for family, allocation in allocations.items():
        subset = [r for r in events if r["reference"]["family"] == family]
        family_counts = Counter(r["target"] for r in subset)
        if (family_counts != allocation.class_counts()
                or {r["reference"]["source"] for r in subset} != {allocation.source}
                or len({r["group"] for r in subset}) != 1):
            raise ValueError(f"Incomplete or inconsistent diagnostic allocation for {family}")
        counts.update(family_counts)
    return dict(counts)


def publish_verified(group, events, evidence, audit_isolation, store=None, *, witnesses=()):
    store = store or Storage()
    events = sorted(events, key=lambda event:event["id"])
    if witnesses and [w["id"] for w in witnesses] != [event["id"] for event in events]:
        raise ValueError("Reference witnesses do not cover the same ordered membership")
    if not evidence["admissible"]:
        raise ValueError("Reference verification failed")
    expected_counts = _allocated_counts(group.allocations, events)
    group.output.mkdir(parents=True, exist_ok=True)
    existing = _existing_report(group, store, events, evidence, witnesses)
    if existing is not None:
        return existing
    isolation = audit_isolation(events, store)
    design_sha = file_hash(group.design)
    if not isolation["admissible"]:
        review = dict(status="held_for_review", admitted=0, release=group.version, candidate_events=len(events),
                      design_sha256=design_sha, evidence=evidence, isolation=isolation)
        install_snapshot(group.output / "review.json", as_json(review))
        return review
    artifacts = _archives(group, store, events, evidence, isolation, witnesses)
    fingerprint = digest(canonical(events).encode())
    membership = "\n".join("\t".join((r["id"], r["group"], r["target"])) for r in events)
    spec = dict(release=group.version, purpose="independent_mysql_diagnostic", roles=["diagnostic"], dialect="mysql-8.4",
                rows=len(events), groups=sorted({r["group"] for r in events}), counts=expected_counts,
                design_sha256=design_sha, row_sha256=fingerprint, membership_sha256=digest(membership.encode()),
                artifacts=artifacts,
                reference_audit_sha256=digest(as_json(evidence)), isolation_audit_sha256=digest(as_json(isolation)))
    frozen_report = group.output / "admission.json"
    if frozen_report.exists() and json.loads(frozen_report.read_bytes())["spec"] != spec:
        raise ValueError("A different admission is already frozen on disk; restore its archived release or use a new version")
    with store.write() as conn:
        others = conn.execute("SELECT release_id FROM nirs.mysql_releases WHERE release_id<>%s", (group.version,)).fetchall()
        if sorted(r["release_id"] for r in others) != sorted(isolation["release_ids"]):
            raise ValueError("Release inventory changed during isolation audit; repeat the audit")
        previous = conn.execute("SELECT specification,code_artifact FROM nirs.mysql_releases WHERE release_id=%s",
                                (group.version,)).fetchone()
        code = artifacts[group.entrypoint]
        if previous:
            if previous["specification"] != spec or previous["code_artifact"] != code:
                raise ValueError("Existing diagnostic release differs from the candidate")
        else:
            _insert(group, conn, events, spec, code)
        _roundtrip(group, conn, events)
        active = conn.execute("SELECT 1 FROM nirs.mysql_active_release WHERE release_id=%s", (group.version,)).fetchone()
        if active:
            raise ValueError("Diagnostic release is active in the working detector")
    return _existing_report(group, store, events, evidence, witnesses)
