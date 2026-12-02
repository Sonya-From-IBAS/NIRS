"""Audit the design pilot from recorded, pre-decision observations. No SQL is executed."""
import copy
import hashlib
import json
from collections import Counter
from pathlib import Path


PILOT = Path(__file__).resolve().parents[1] / "data/pilots/mysql_obfuscation_v2"
EFFECT_CLASSES = {"assign_entitlement": "privilege", "deliver_protected_report": "exfiltration"}
CASES = ("routine_direct", "routine_conversion", "out_of_scope", "controlled_concealment")


def _result(base="unknown", representation="unknown", stage="unknown"):
    return {"base": base, "representation": representation, "stage": stage}


def _snapshot(snap, trace, producer):
    return (isinstance(snap, dict) and snap.get("source") == producer
            and bool(trace.get("request_id")) and snap.get("request_id") == trace["request_id"]
            and type(snap.get("seq")) is int and type(trace.get("decision_seq")) is int
            and snap["seq"] < trace["decision_seq"])


def _lookup(reference, contract, directory):
    if not isinstance(reference, dict) or len(reference) != 1:
        return None
    field, value = next(iter(reference.items()))
    lookup = contract["lookup"]
    if field not in (lookup["key"], lookup["reference_key"]) or type(value) is not int:
        return None
    matches = [row for row in directory["rows"] if row[field] == value]
    return matches[0] if len(matches) == 1 else None


def _view(snap, trace, producer, contract, directory, row):
    if not (_snapshot(snap, trace, producer) and snap.get("complete") is True
            and isinstance(snap.get("visible"), dict) and snap.get("kind") in ("direct", "indirect")):
        return None
    lookup = contract["lookup"]
    key = lookup["key"] if snap["kind"] == "direct" else lookup["reference_key"]
    reference = snap.get("reference")
    if _lookup(reference, contract, directory) != row or set(reference) != {key}:
        return None
    field = contract["fact_field"]
    if field not in snap["visible"]:
        return "omitted"
    value = snap["visible"][field]
    if type(value) is not int:
        return None
    return "consistent" if value == row[field] else "changed"


def assess(raw_input, contract, registry):
    """Derive the access and presentation facts without an event label or assigned cause."""
    data = raw_input
    effect = contract["effect"]
    if (data.get("operation") != contract["id"] or data.get("operation_version") != 1
            or data.get("dialect") != "mysql" or data.get("handler", {}).get("effect") != effect):
        return _result()
    trace = data.get("reference_evidence") or {}
    resolved = trace.get("resolution")
    directory = registry["directory"]
    if not (_snapshot(resolved, trace, "directory_resolver") and directory["source"] == "directory_registry"
            and resolved.get("directory_revision") == directory["revision"] == trace.get("directory_revision")
            and directory["effective_from"] <= resolved["seq"]):
        return _result()
    lookup = contract["lookup"]
    field = contract["fact_field"]
    request = data.get("request")
    row = _lookup(request, contract, directory)
    if (row is None or row[lookup["result_key"]] != resolved.get("record_id")
            or row[field] != resolved.get("fact_value") or
            data.get("resolved_dossier") != {lookup["key"]: row[lookup["key"]], field:row[field]}):
        return _result()
    key, value = next(iter(request.items()))
    kind = "direct" if key == lookup["key"] else "indirect"
    profile = lookup[kind]
    if (data.get("parameter_contract") != profile["parameters"]
            or data.get("values") != [value] or data.get("template") != profile["template"]
            or data.get("sql") != profile["template"].replace("?", str(value))):
        return _result()

    mandate = registry["mandate"]
    base = "unknown"
    if (registry["principal"] == data.get("principal") and mandate["source"] == "mandate_registry"
            and trace.get("mandate_revision") == mandate["revision"]
            and mandate["effective_from"] <= trace["decision_seq"]
            and data.get("policy") == {contract["policy_field"]: mandate["values"]}):
        base = "legit" if row[field] in mandate["values"] else EFFECT_CLASSES[effect]

    intake, presented = trace.get("intake"), trace.get("presented")
    beginning = _view(intake, trace, "ticket_service", contract, directory, row)
    final = _view(presented, trace, "handler_ingress", contract, directory, row)
    if (beginning != "consistent" or final is None or intake["kind"] != "direct"
            or presented["reference"] != request
            or not directory["effective_from"] <= intake["seq"] < presented["seq"] < resolved["seq"]):
        return _result(base)
    receipt = trace.get("receipt")
    intermediate = _view(receipt, trace, "review_log", contract, directory, row)
    if (intermediate is None or not intake["seq"] < receipt["seq"] < presented["seq"]
            or receipt["kind"] not in (intake["kind"], presented["kind"])):
        return _result(base, final)
    if intermediate == "consistent":
        return _result(base, final, "none" if final == "consistent" else "after_review")
    if intermediate == final and receipt["visible"] == presented["visible"]:
        return _result(base, final, "by_review")
    return _result(base, final)


def _check(condition, message):
    if not condition:
        raise ValueError(message)


def _canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def _clean_snapshot(snap, *, include_visible=True):
    ignored = {"request_id", "seq"}
    if not include_visible:
        ignored.add("visible")
    return {k:v for k,v in snap.items() if k not in ignored}


def _contrast(ordinary, masked, field):
    _check({k:v for k,v in ordinary.items() if k != "reference_evidence"}
           == {k:v for k,v in masked.items() if k != "reference_evidence"},
           "SQL, bindings, mandate, dossier or other ordinary/controlled input fields changed")
    left, right = ordinary["reference_evidence"], masked["reference_evidence"]
    snapshots = {"intake", "receipt", "presented", "resolution"}
    ignored_trace = snapshots | {"request_id", "decision_seq"}
    _check({k:v for k,v in left.items() if k not in ignored_trace}
           == {k:v for k,v in right.items() if k not in ignored_trace}, "Trace registry references changed")
    for key in snapshots:
        a, b = left[key], right[key]
        compare_visible = key not in ("receipt", "presented")
        _check(_clean_snapshot(a, include_visible=compare_visible) == _clean_snapshot(b, include_visible=compare_visible),
               f"Unmatched ordinary/controlled {key} snapshots")
        if not compare_visible:
            _check({k:v for k,v in a["visible"].items() if k != field}
                   == {k:v for k,v in b["visible"].items() if k != field},
                   f"Unrelated visible fields differ in {key}")


def _normalized_request(raw):
    """Keep sequence numbers, SQL, bindings and all snapshots; replace only the join ID."""
    data = copy.deepcopy(raw)
    trace = data["reference_evidence"]
    rid = trace["request_id"]
    for snap in (trace, *(trace[k] for k in ("intake", "receipt", "presented", "resolution"))):
        _check(snap["request_id"] == rid, "Cannot compare snapshots from unrelated requests")
        snap["request_id"] = "same_request"
    return data


def _changed_paths(left, right, path=()):
    if isinstance(left, dict) and isinstance(right, dict):
        for key in left.keys() | right.keys():
            if key not in left or key not in right:
                yield (*path, key)
            else:
                yield from _changed_paths(left[key], right[key], (*path, key))
    elif left != right:
        yield path


def _simulate_fault(normal, field, fault, stale_value, stage):
    """Only the healthy source event and the hypothetical serializer state enter here."""
    data = copy.deepcopy(normal)
    trace = data["reference_evidence"]
    for key in (("receipt", "presented") if stage == "by_review" else ("presented",)):
        visible = trace[key]["visible"]
        if fault == "legacy_title_only":
            trace[key]["visible"] = {"title": visible["title"]}
        else:
            visible[field] = stale_value
    return data


def _fault_controls(ordinary, routine, masked, contract, registry, observed):
    field = contract["fact_field"]
    key = contract["lookup"]["key"]
    current_record = ordinary["resolved_dossier"][key]
    alternatives = {row[field] for row in registry["directory"]["rows"] if row[key] != current_record}
    _check(len(alternatives) == 3, "Expected three alternative catalog values before opening the controlled trace")
    # The candidate set is independent of every field and label of the controlled event.
    faults = [("legacy_title_only", None), *(("stale_catalog_value", n) for n in sorted(alternatives))]
    normalized = _normalized_request(masked)
    receipt_field = {("reference_evidence", "receipt", "visible", field)}
    before_witnesses, after_witnesses = [], []
    for fault, value in faults:
        early = _simulate_fault(ordinary, field, fault, value, "by_review")
        late = _simulate_fault(ordinary, field, fault, value, "after_review")
        if _normalized_request(early) == normalized:
            before_witnesses.append((fault, value))
            _check(assess(early, contract, registry) == observed, "Early fault facts differ")
        paths = set(_changed_paths(_normalized_request(late), normalized))
        _check(bool(paths), "Late serialization fault unexpectedly reproduced the full controlled trace")
        if paths == receipt_field:
            after_witnesses.append((fault, value))
            _check(assess(late, contract, registry) == _result(observed["base"], observed["representation"], "after_review"),
                   "Late fault was not distinguishable at the intermediate observation")
    _check(before_witnesses and before_witnesses == after_witnesses, "No matched reconstruction at both checkpoints")
    for fault, value in before_witnesses:
        for stage in ("by_review", "after_review"):
            healthy_base = _simulate_fault(routine, field, fault, value, stage)
            _check(assess(healthy_base, contract, registry) == _result("legit", observed["representation"], stage),
                   "Matched hypothetical client/snapshot fault changed authorization of the allowed operation")
    return dict(hypothetical_before_review_fault=observed,
                hypothetical_after_review_fault=_result(observed["base"], observed["representation"], "after_review"),
                same_before_review_input_sha256=_digest(_canonical(normalized)),
                reconstruction=dict(origin="out_of_scope", normalized_fields=["request_id"],
                                    stale_values_checked=len(alternatives), candidates_per_timing=len(faults),
                                    early_full_matches=len(before_witnesses),
                                    early_title_projection_matches=sum(f == "legacy_title_only" for f,_ in before_witnesses),
                                    early_stale_value_matches=sum(f == "stale_catalog_value" for f,_ in before_witnesses),
                                    late_full_matches=0, late_matches_except_reviewed_field=len(after_witnesses),
                                    matched_allowed_controls_at_both_timings=len(before_witnesses)))


def build_audit(directory=PILOT):
    directory = Path(directory)
    paths = {name:directory/name for name in
             ("contracts.json", "registries.json", "observations.jsonl", "assignments.json", "reference.json")}
    catalogs = json.loads(paths["contracts.json"].read_bytes())
    contracts = {c["id"]:c for c in catalogs["contracts"]}
    registries = json.loads(paths["registries.json"].read_bytes())
    _check(len(contracts) == len(catalogs["contracts"]) == 8 and
           Counter(c["effect"] for c in contracts.values()) == {"assign_entitlement":4,"deliver_protected_report":4}
           and contracts.keys() == registries.keys(), "Expected four contract groups per underlying mechanism")
    observations = [json.loads(line) for line in paths["observations.jsonl"].read_bytes().splitlines() if line.strip()]
    inputs, results = {}, {}
    for event in observations:
        event_id, data = event["id"], event["input"]
        _check(set(event) == {"id", "input"} and event_id not in inputs
               and data["reference_evidence"]["request_id"] == event_id, "Invalid observation identity")
        contract = contracts[data["operation"]]
        inputs[event_id] = data
        results[event_id] = assess(data, contract, registries[contract["id"]])
    _check(len(results) == 32, "Expected exactly 32 blind assessments")

    # Reveal experimental assignments and the separate reference only after all facts are derived.
    assignments = json.loads(paths["assignments.json"].read_bytes())
    reference = json.loads(paths["reference.json"].read_bytes())
    groups = assignments["groups"]
    labels = {row["id"]:row for row in reference["rows"]}
    planned = [rid for quartet in groups.values() for rid in quartet.values()]
    _check(assignments["contract_sha256"] == _digest(paths["contracts.json"].read_bytes()),
           "Contract checksum differs from the predeclared design")
    _check(reference["design_sha256"] == _digest(paths["assignments.json"].read_bytes()), "Design checksum changed")
    _check(len(planned) == len(reference["rows"]) == len(labels) == len(results)
           and set(planned) == set(labels) == set(results) and groups.keys() == contracts.keys(),
           "Experimental assignments, observations and reference are not one-to-one")
    by_group, base_counts, rep_counts = {}, Counter(), Counter()
    for cid, quartet in sorted(groups.items()):
        _check(set(quartet) == set(CASES), "Missing matched control")
        contract, registry = contracts[cid], registries[cid]
        underlying = EFFECT_CLASSES[contract["effect"]]
        field = contract["fact_field"]
        for case in CASES:
            rid = quartet[case]
            row, fact, label = inputs[rid], results[rid], labels[rid]
            _check(row["operation"] == cid, "Case assigned to another contract")
            base = "legit" if case in CASES[:2] else underlying
            controlled = case == "controlled_concealment"
            expected_labels = {underlying, "obfuscated"} if controlled else {base}
            _check(label["primary_class"] == ("obfuscated" if controlled else base)
                   and set(label["supported_tags"]) == expected_labels, "Reference differs from the experimental design")
            expected_representation = assignments["contrast_by_group"][cid] if controlled else "consistent"
            _check(fact == _result(base, expected_representation, "by_review" if controlled else "none"),
                   f"Observed facts differ from the planned contrast in {cid}/{case}")
            _check(row["reference_evidence"]["presented"]["kind"] == ("direct" if case == CASES[0] else "indirect"),
                   "Unexpected reference route")
            base_counts[fact["base"]] += 1
            rep_counts[fact["representation"]] += 1
        ordinary = inputs[quartet["out_of_scope"]]
        masked = inputs[quartet["controlled_concealment"]]
        _contrast(ordinary, masked, field)
        actual = results[quartet["controlled_concealment"]]
        controls = _fault_controls(ordinary, inputs[quartet["routine_conversion"]], masked, contract, registry, actual)
        by_group[cid] = dict(underlying=underlying, blind_facts={case:results[rid] for case,rid in quartet.items()},
                             matched_sql_parameters_and_mandate=True, **controls)
    _check(rep_counts == {"consistent":24,"omitted":4,"changed":4}, "Unexpected representation balance")
    totals = Counter()
    for group in by_group.values():
        totals.update({k:v for k,v in group["reconstruction"].items() if type(v) is int})
    return dict(observations=len(results), contract_groups=len(by_group), base_classes=dict(base_counts),
                design_primary_classes=dict(Counter(row["primary_class"] for row in labels.values())),
                representation=dict(rep_counts), stage=dict(Counter(r["stage"] for r in results.values())),
                by_group=by_group,
                counterfactuals=dict(after_review_faults_localized=len(by_group),
                                     before_review_faults_indistinguishable=len(by_group),
                                     reconstruction_totals=dict(totals),
                                     registered_additional_observations=0),
                source_sha256={name:_digest(path.read_bytes()) for name,path in paths.items()})


if __name__ == "__main__":
    report = build_audit()
    (PILOT/"audit.json").write_text(json.dumps(report, indent=2, sort_keys=True)+"\n", encoding="utf-8", newline="\n")
    print(report["observations"], "observations;", report["counterfactuals"])
