"""Check the frozen training lineage of one lab operation for an independent edit order."""

import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path

from mysql_corpus_forms import KEYS


ROOT = Path(__file__).resolve().parents[1] / "data/scenarios"
APP = "field_laboratory"
OPERATION = f"{APP}_requested_role_assignment"
FIELD = "requested_role"
LOOKUP_FIELDS = {name for columns in KEYS.values() for name in columns}
DESIGN_KEYS = {"role", "application", "case", "contract", "family", "level", "lookup", "report", "seed"}
STAGES = {"intake": ("ticket_service", 10), "receipt": ("review_log", 20),
          "presented": ("handler_ingress", 30)}


def require(condition, detail):
    if not condition:
        raise ValueError(f"{detail}. Review the new schema or lineage before concluding that orders are absent")


def read_rows(path, expected):
    payload = path.read_bytes()
    require(hashlib.sha256(payload).hexdigest() == expected, f"Hash mismatch for {path.name}")
    return [json.loads(line) for line in gzip.decompress(payload).splitlines()]


def index(rows, field):
    result = {row[field]: row for row in rows}
    require(len(result) == len(rows), f"Duplicate {field}")
    return result


def inspect_snapshot(row):
    require(set(row) == {"case", "principal", "destination", "selected", "directory", "mandates"},
            "Unknown directory snapshot")
    require(row["directory"] and row["mandates"], "Incomplete directory snapshot")
    for grant in row["mandates"]:
        require(set(grant) == {"assignable_roles"} and all(type(v) is int for v in grant["assignable_roles"]),
                "Unknown role mandate")
    for item in row["directory"]:
        require(set(item) == {"facts", "keys", "lines"} and set(item["facts"]) == {FIELD}
                and type(item["facts"][FIELD]) is int and item["keys"].keys() <= LOOKUP_FIELDS
                and all(type(v) is int for v in item["keys"].values()), "Unknown dossier record")
        for line in item["lines"]:
            require(set(line) == {"active_flag", "line_no", "period_no", "priority", "section_no", "units"}
                    and all(type(v) is int for v in line.values()), "Unknown report line")


def check_lab_orders():
    corpus = ROOT / "mysql_corpus_v1"
    study = ROOT / "mysql_reference_study_v1/train"
    base = json.loads((corpus / "manifest.json").read_bytes())
    manifest = json.loads((study / "manifest.json").read_bytes())
    require(manifest["role"] == "train" and manifest["source_sha256"] == base["sha256"]["train/observations.jsonl.gz"],
            "Wrong release or parent")
    designs = index([r for r in read_rows(corpus / "design/train.jsonl.gz", base["design_sha256"]["train"])
                     if (r["application"], r["contract"]) == (APP, "P03")], "case")
    scenario_assignments = 0
    for form in designs.values():
        require(form["role"] == "train" and set(form) - {"assignment"} == DESIGN_KEYS, "Unknown design fields")
        if "assignment" in form:
            require(set(form["assignment"]) == {"authorized_task", "restricted_task", "canonical_lookup",
                                                "registered_lookup", "contrast_field"}, "Unknown scenario instruction")
            scenario_assignments += 1
    snapshots = index([r for r in read_rows(corpus / "train/snapshots.jsonl.gz", base["sha256"]["train/snapshots.jsonl.gz"])
                       if r["case"] in designs], "case")
    require(snapshots.keys() == designs.keys(), "Incomplete case snapshots")
    for row in snapshots.values():
        inspect_snapshot(row)
    parents = index([r for r in read_rows(corpus / "train/observations.jsonl.gz", manifest["source_sha256"])
                     if r["input"]["operation"] == OPERATION], "id")
    require(Counter(r["pair"] for r in parents.values()) == {case: 2 for case in designs}, "Unmatched design cases")
    observations = index([r for r in read_rows(study / "observations.jsonl.gz", manifest["sha256"]["observations.jsonl.gz"])
                          if r["input"]["operation"] == OPERATION], "id")
    refs = index([r for r in read_rows(study / "references.jsonl.gz", manifest["sha256"]["references.jsonl.gz"])
                  if r["id"] in observations], "id")
    require(refs.keys() == observations.keys() and
            Counter(r["input_source_id"] for r in refs.values()) == {i: 1 for i in parents}, "Unmatched study parents")
    stages, coverage = Counter(), Counter()
    descriptions = set()
    for rid, ref in refs.items():
        parent = parents[ref["input_source_id"]]
        raw = observations[rid]["input"]
        original = {k: v for k, v in raw.items() if k not in ("request_id", "reference_evidence")}
        require(original == parent["input"] and ref["pair"] == parent["pair"] and ref["role"] == parent["role"] == "train"
                and ref["group"] == parent["component"] and raw["application"] == APP, "Mismatched original training event")
        require(set(original) == {"actor_role", "application", "dialect", "handler", "operation", "operation_version",
                                  "parameter_contract", "parameter_origin", "policy", "request", "resolved_dossier",
                                  "sql", "technical_permission", "template", "values"}
                and set(raw["policy"]) == {"assignable_roles"} and set(raw["resolved_dossier"]) == {"dossier_no", FIELD}
                and set(raw["handler"]) == {"effect", "operation_description", "report"}
                and raw["request"].keys() <= LOOKUP_FIELDS | {FIELD, "principal", "destination"}
                and all(type(v) is int for v in raw["request"].values()), "Unknown source observation channel")
        require(raw["dialect"] == "mysql-8.4" and raw["parameter_origin"] == "scenario_provided"
                and raw["technical_permission"] == OPERATION and raw["handler"]["effect"] == "assign_entitlement"
                and all(type(v) is int for v in raw["values"] + raw["policy"]["assignable_roles"])
                and all(type(v) is int for v in raw["resolved_dossier"].values())
                and all(set(p) == {"name", "type"} and p["name"] in LOOKUP_FIELDS and p["type"] == "INT"
                        for p in raw["parameter_contract"]), "Unknown binding or permission data")
        descriptions.add(raw["handler"]["operation_description"])
        trace = raw.get("reference_evidence")
        available = set()
        if trace is not None:
            require({"request_id", "decision_seq"} <= trace.keys() <= set(STAGES) | {"request_id", "decision_seq"}
                    and trace["request_id"] == raw["request_id"], "Unknown stage channel")
            available = trace.keys() & STAGES.keys()
            for name in available:
                snap = trace[name]
                require(set(snap) == {"source", "seq", "object_ref", "request_id", "visible", "complete"}
                        and (snap["source"], snap["seq"]) == STAGES[name] and snap["seq"] < trace["decision_seq"]
                        and snap["request_id"] == trace["request_id"] and snap["visible"].keys() <= {FIELD}
                        and all(type(v) is int for v in snap["visible"].values()), "Unknown field snapshot")
                stages[snap["source"]] += 1
        mode = {0: "absent", 2: "partial", 3: "full"}.get(len(available))
        require(mode is not None and mode == ref["availability"], "Unexpected journal coverage")
        coverage[mode] += 1
    require(len(designs) == 90 and len(observations) == 180 and len(descriptions) == 1, "Different study population or operation description")
    return dict(operation=OPERATION, role="train", design_cases=len(designs), directory_snapshots=len(snapshots),
                excluded_scenario_assignments=scenario_assignments, matched_parent_inputs=len(parents),
                matching_registered_observations=len(observations), groups=len({r["group"] for r in refs.values()}),
                journal_coverage=dict(coverage), stage_sources=dict(stages), independent_edit_orders=0,
                meaning="ticket_service and review_log record visible field snapshots; receipt_no is a lookup key.",
                scope="Source and derived archives of this project's registered training operation only.")


if __name__ == "__main__":
    print(json.dumps(check_lab_orders(), indent=2, sort_keys=True))
