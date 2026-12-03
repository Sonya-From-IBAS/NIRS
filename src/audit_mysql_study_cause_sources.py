"""Trace possible cause evidence through the registered contextual training inputs."""
import csv
import io
import json
from collections import Counter, defaultdict

from check_mysql_study_journal_parity import replay_snapshots
from mysql_corpus_design import read_gz
from mysql_study_training_features import JOURNAL_FEATURE_NAMES, study_contract_key, study_features, training_contracts
from mysql_superviz_registry import install_snapshot
from prepare_mysql_study_training import FROZEN_ASSIGNMENTS, OUT as TRAIN, SOURCE, SOURCE_FILE, render_trace, require, source_rows
from register_mysql_study_training import PUBLIC_DOMAINS, VERSION, load_training
from storage import ROOT, digest
from train_mysql_grouped import as_json


OUT = ROOT / "results/mysql_study_cause_sources"
BASE_FIELDS = {"actor_role", "application", "dialect", "operation", "operation_version", "parameter_contract",
               "parameter_origin", "policy", "request", "sql", "technical_permission", "template", "values"}
BUSINESS_FIELDS = {"request": {"as_of", "member_id", "operator", "purpose", "reader_no", "recipient",
                               "recipient_id", "shift_no"},
                   "resolved_card": {"reader_no"}, "resolved_dossier": {"destination", "principal"}}


def verify_base(raw, source, contract):
    """Account for each channel before the study journal is attached."""
    location = contract["source"]
    extra = {"request": set(), "resolved_card": {"resolved_card"}, "resolved_dossier": {"resolved_dossier", "handler"}}
    require(location in extra and set(source) == BASE_FIELDS | extra[location], "Unreviewed source field or channel")
    core = {k:v for k,v in raw.items() if k not in {"request_id", "reference_evidence"}}
    require(core == source, "The registered input differs from its source before journal attachment")
    if "handler" in core:
        require(set(core["handler"]) == {"effect", "operation_description", "report"} and
                core["handler"]["effect"] == contract["effect"], "Unreviewed handler metadata")
    names = contract["templates"][core["template"]]
    request = core["request"]
    permitted = set(names) | BUSINESS_FIELDS[location] | {contract["fact_field"]}
    require(request.keys() <= permitted and all(type(v) is int for v in request.values()),
            "Unreviewed request field or type")
    features = study_features(core, contract)
    require(features["reference.mandate_known"] and not any(features[k] for k in JOURNAL_FEATURE_NAMES),
            "Parent rights, directory or journal differ from expected source")


def verify_journal(raw, assignment, contract):
    coverage, bits = replay_snapshots(raw, contract["fact_field"])
    require(coverage == assignment["availability"], "Observed journal availability disagrees with assignment")
    if coverage == "absent":
        require("request_id" not in raw and "reference_evidence" not in raw, "Unexpected latent journal in model input")
    else:
        # Give the emitter no cause or class. If another source or cause-specific field
        # is required to reproduce even one observed snapshot, this audit must fail.
        trace = render_trace(raw, contract, {k:assignment[k] for k in ("id", "change", "stage")})
        missing = assignment["missing_snapshot"]
        if missing:
            del trace[missing]
        require(raw["reference_evidence"] == trace, "Observed journal has unexplained content")
    return coverage, bits


def audit(rows, parents, planned, catalog):
    counts = defaultdict(Counter)
    channels, handler_descriptions, form_names = {}, {}, {}
    causes, public = Counter(), Counter()
    seen = set()
    for row in rows:
        raw, ref = row["input"], row["study_reference"]
        require(ref["role"] == "train", "Audit accepts training rows only")
        if raw["application"].lower() in PUBLIC_DOMAINS:
            require(not row["group"].startswith("ctx/") and ref["availability"] == "absent"
                    and raw.get("reference_evidence") is None, "Unexpected public context")
            public[row["target"]] += 1
            continue
        key = study_contract_key(raw)
        contract = catalog[key]
        assignment = planned[row["id"]]
        require(row["id"] == ref["id"] and row["id"] not in seen and row["group"] == "ctx/"+ref["group"]
                and all(assignment[k] == ref[k] for k in ("input_source_id", "source_id", "group", "cause",
                                                        "stage", "change", "availability")),
                "Registered row and prior assignment disagree")
        seen.add(row["id"])
        verify_base(raw, parents[ref["input_source_id"]], contract)
        if "handler" in raw:
            desc, form = raw["handler"]["operation_description"], raw["handler"]["report"]
            require(handler_descriptions.setdefault(key, desc) == desc
                    and form_names.setdefault(raw["template"], form) == form,
                    "Description or report form varies within registered operation or template")
        coverage, bits = verify_journal(raw, assignment, contract)
        facts = study_features(raw, contract)
        require(facts == row["study_features"] and bits == tuple(facts[k] for k in JOURNAL_FEATURE_NAMES),
                "Independent snapshot checks differ from the detector input")
        channels[key] = contract["source"]
        group = counts[key]
        group["events"] += 1
        group[coverage] += 1
        group["controlled"] += int(ref["cause"] == "controlled")
        group["ordinary_with_fault"] += int(ref["cause"] == "technical_fault" and row["target"] != "legit")
        causes[ref["cause"]] += 1
    require(seen == set(planned), "Incomplete contextual training membership")
    operations = [dict(application=app, operation=op, version=version, policy_object_source=channels[app,op,version],
                       **{k:count[k] for k in ("events", "full", "partial", "absent", "controlled", "ordinary_with_fault")},
                       independent_cause_records=0) for (app,op,version), count in sorted(counts.items())]
    by_app = {}
    for item in operations:
        bucket = by_app.setdefault(item["application"], Counter())
        bucket["operations"] += 1
        bucket.update({k:item[k] for k in ("events", "full", "partial", "absent", "independent_cause_records")})
    totals = sum(counts.values(), Counter())
    return operations, dict(train_release=VERSION, training_rows=len(rows), public_excluded=dict(public),
                            operations=len(operations), applications=by_app, totals=totals, assigned_causes=causes,
                            independent_cause_records=0, contextual_rows_with_source_verified=len(seen),
                            journal_replayed_from_stage_and_change=totals["full"] + totals["partial"],
                            interpretation="The registered contextual inputs have no independent predecision record "
                            "attributing a field change to an actor or a component fault. The project fixture assigns the "
                            "cause separately. Correlation with the available fields remains possible.")


def run(output=OUT):
    manifest = json.loads((TRAIN/"manifest.json").read_bytes())
    require(digest((TRAIN/"assignments.jsonl.gz").read_bytes()) == FROZEN_ASSIGNMENTS,
            "Frozen assignment archive differs")
    require(digest((SOURCE/SOURCE_FILE).read_bytes()) == manifest["source_sha256"], "Historical input archive differs")
    parents = {r["id"]:r["input"] for r in source_rows()}
    planned = {r["id"]:r for r in read_gz(TRAIN/"assignments.jsonl.gz")}
    records, report = audit(load_training(), parents, planned, training_contracts())
    require(report["totals"]["events"] == len(parents) == len(planned) == 4200 and report["training_rows"] == 5600,
            "Unexpected training release size")
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=records[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(records)
    output.mkdir(parents=True, exist_ok=True)
    report["operations_sha256"] = install_snapshot(output/"operations.csv", stream.getvalue().encode())
    report["assignment_sha256"] = FROZEN_ASSIGNMENTS
    report["source_train_sha256"] = manifest["source_sha256"]
    install_snapshot(output/"summary.json", as_json(report))
    return report


if __name__ == "__main__":
    report = run()
    print(report["operations"], dict(report["totals"]), report["independent_cause_records"])
