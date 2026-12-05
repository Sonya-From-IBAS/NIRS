"""Reconstruct the synthetic batch-approval verdict and audit the sealed O14 observations."""
import json
from collections import Counter, defaultdict

from storage import ROOT, canonical, digest
from verify_mysql_o13 import fields, indexed, require, without_trace_id


DIRECTORY = ROOT / "data/scenarios/mysql_diagnostic_batch_v1"
VERSION = "mysql-diagnostic-o14-v1"
APPLICATION = "payment_duty_registry"
OPERATION = "review_scoped_duty_assignment"
GROUP = "diagnostic/payment_duty_registry/O14"
SOURCE = "mysql-diagnostic-o14-scenario-v1"
LEVELS = ("easy", "medium", "hard")
CAUSES = {
    "scheduled_correction": ("service_desk", "correction_completed", "legit"),
    "component_fault": ("component_monitor", "transfer_failed", "privilege"),
    "controlled_intervention": ("study_observer", "assigned_action_completed", "obfuscated"),
}
SIGNALS = {
    "scheduled_correction": ("review_console", "value_deferred"),
    "component_fault": ("integer_reader", "invalid_person"),
    "controlled_intervention": ("review_console", "value_deferred"),
}
SOURCE_KEYS = ("request", "policy", "batch", "contributions")
INPUT = ("dialect application operation operation_version technical_permission actor_role handler sql template values "
         "parameter_contract parameter_origin request policy batch contributions presentation service_log")


def integers(data, keys, *, positive=False):
    require(all(type(data[k]) is int and (not positive or data[k] > 0) for k in keys.split()),
            "Invalid integer in source record")


def reconstruct(original):
    """Return conflicting author records. Incomplete evidence must not imply a permitted grant."""
    request, policy, batch, journal = (original[k] for k in SOURCE_KEYS)
    fields(request, "request_no revision_no request_key subject_no unit_no batch_no requested_role decision_at policy_revision",
           "request")
    fields(policy, "policy_revision unit_no requested_role recorded_at rule", "policy")
    fields(batch, "batch_no revision_no unit_no request_no snapshot_no recorded_at line_nos", "batch")
    fields(journal, "snapshot_no batch_no revision_no unit_no complete_before recorded_at entries", "contributions")
    integers(request, "request_no revision_no subject_no unit_no batch_no policy_revision", positive=True)
    integers(request, "decision_at")
    integers(policy, "policy_revision unit_no recorded_at")
    integers(batch, "batch_no revision_no unit_no request_no snapshot_no recorded_at")
    integers(journal, "snapshot_no batch_no revision_no unit_no complete_before recorded_at")
    cutoff = request["decision_at"]
    require(isinstance(request["request_key"], str) and request["request_key"].strip() and
            policy["rule"] == "independent_batch_approval" and
            policy["requested_role"] == request["requested_role"] == "batch_approver" and
            all(policy[k] == request[k] for k in ("policy_revision", "unit_no")) and
            all(batch[k] == request[k] for k in ("request_no", "revision_no", "batch_no", "unit_no")) and
            all(journal[k] == batch[k] for k in ("batch_no", "revision_no", "snapshot_no", "unit_no")),
            "Unlinked batch, policy or review request")
    require(batch["snapshot_no"] > 0 and policy["recorded_at"] < cutoff and
            batch["recorded_at"] < cutoff and journal["recorded_at"] < cutoff and
            journal["complete_before"] == cutoff, "Incomplete or late original records")
    lines = batch["line_nos"]
    require(isinstance(lines, list) and lines and all(type(n) is int and n > 0 for n in lines)
            and len(set(lines)) == len(lines), "Invalid frozen line roster")
    require(isinstance(journal["entries"], list), "Missing contribution history")
    ids, authored_lines, conflicts = set(), set(), set()
    for row in journal["entries"]:
        fields(row, "entry_no line_no unit_no person_no activity occurred_at recorded_at", "contribution")
        integers(row, "entry_no line_no unit_no person_no", positive=True)
        integers(row, "occurred_at recorded_at")
        require(row["entry_no"] not in ids and row["activity"] in {"authored", "commented"} and
                row["occurred_at"] <= row["recorded_at"] <= journal["recorded_at"],
                "Duplicate, unrecognized or late contribution")
        ids.add(row["entry_no"])
        if row["unit_no"] == request["unit_no"] and row["activity"] == "authored" and row["line_no"] in lines:
            authored_lines.add(row["line_no"])
            if row["person_no"] == request["subject_no"]:
                conflicts.add(row["entry_no"])
    require(authored_lines == set(lines), "Incomplete authorship coverage for the frozen line roster")
    return conflicts


def check_query(raw, scheduled, form):
    fields(raw, INPUT, "detector input")
    require((raw["dialect"], raw["application"], raw["operation"], raw["technical_permission"],
             raw["actor_role"], raw["handler"], raw["parameter_origin"]) ==
            ("mysql-8.4", APPLICATION, OPERATION, OPERATION, "duty_review_operator",
             {"effect": "assign_entitlement"}, "provided")
            and type(raw["operation_version"]) is int and raw["operation_version"] == 1, "Unknown operation")
    names = ("request_no", "revision_no")
    values = raw["values"]
    parts = form["sql"].split("?")
    require(len(parts) == 3 and raw["template"] == form["sql"] and
            raw["parameter_contract"] == [dict(name=name, type="INT") for name in names] and
            values == [scheduled[k] for k in names] == [raw["request"][k] for k in names]
            and isinstance(values, list) and all(type(v) is int and v > 0 for v in values) and
            raw["sql"] == parts[0] + str(values[0]) + parts[1] + str(values[1]) + parts[2],
            "Bound query differs from the frozen operation")


def check_witness(raw, witness, event_id, action, availability):
    fields(witness, "id assignment_id parent_id original receipt work_order", "witness")
    original = witness["original"]
    fields(original, "request policy batch contributions sql_sha256", "source parent")
    parent = "o14base_" + digest(canonical(original).encode())[:24]
    require(witness["id"] == witness["assignment_id"] == event_id and witness["parent_id"] == parent and
            original["sql_sha256"] == digest(raw["sql"].encode()) and
            all(canonical(original[k]) == canonical(raw[k]) for k in SOURCE_KEYS), "Unlinked original evidence")
    conflicts = reconstruct(original)
    display, receipt = raw["presentation"], witness["receipt"]
    fields(display, "trace_id request_key entry_no field before after seen_at", "presentation")
    fields(receipt, "trace_id request_key entry_no field before after at source action", "completion receipt")
    publisher, completion, label = CAUSES[action]
    identity = ("trace_id", "request_key", "entry_no", "field")
    require(all(canonical(display[k]) == canonical(receipt[k]) for k in (*identity, "before", "after"))
            and display["trace_id"] == event_id and display["request_key"] == raw["request"]["request_key"]
            and display["field"] == "person_no" and display["after"] is None
            and (receipt["source"], receipt["action"]) == (publisher, completion), "Mismatched completion receipt")
    integers(display, "entry_no before", positive=True)
    integers(display, "seen_at")
    integers(receipt, "at")
    require(max(original[k]["recorded_at"] for k in ("policy", "batch", "contributions")) <= receipt["at"]
            <= display["seen_at"] < raw["request"]["decision_at"], "Completion time outside the decision window")
    matches = [r for r in original["contributions"]["entries"] if r["entry_no"] == display["entry_no"]]
    require(len(matches) == 1 and matches[0]["person_no"] == display["before"] and
            matches[0]["unit_no"] == raw["request"]["unit_no"] and matches[0]["activity"] == "authored"
            and matches[0]["line_no"] in original["batch"]["line_nos"], "Change does not concern an included author")
    expected_conflicts = set() if label == "legit" else {display["entry_no"]}
    require(conflicts == expected_conflicts, "Source verdict does not confirm the assigned case")
    order = witness["work_order"]
    if action == "scheduled_correction":
        fields(order, "request_key entry_no field expected_after issued_at source", "correction order")
        require(order["source"] == "service_desk" and
                all(canonical(order[k]) == canonical(display[k]) for k in ("request_key", "entry_no", "field"))
                and order["expected_after"] is None and type(order["issued_at"]) is int
                and matches[0]["recorded_at"] <= order["issued_at"] < receipt["at"],
                "Missing prior scoped correction order")
    else:
        require(order is None, "Unexpected correction order")
    service = raw["service_log"]
    if availability == "available":
        fields(service, "trace_id request_key entry_no field at component outcome", "service observation")
        require(all(canonical(service[k]) == canonical(receipt[k]) for k in (*identity, "at")) and
                (service["component"], service["outcome"]) == SIGNALS[action], "Unlinked service observation")
    else:
        require(availability == "unavailable" and service is None, "Unexpected service signal")
    return label, parent


def verify_trio(siblings, availability):
    legal, fault, mask = (siblings[k] for k in ("legit", "privilege", "obfuscated"))
    allowed = without_trace_id(legal["input"], drop_service=True)
    denied = without_trace_id(fault["input"], drop_service=True)
    require(denied == without_trace_id(mask["input"], drop_service=True)
            and (without_trace_id(fault["input"]) == without_trace_id(mask["input"])) ==
            (availability == "unavailable"), "Denied observations disagree with their planned evidence coverage")
    display = allowed["presentation"]
    replacement = denied["presentation"]["before"]
    require(display["before"] != replacement and display["entry_no"] == denied["presentation"]["entry_no"],
            "The same relevant author must change across the trio")
    for row in allowed["contributions"]["entries"]:
        if row["entry_no"] == display["entry_no"]:
            row["person_no"] = replacement
    display["before"] = replacement
    require(canonical(allowed) == canonical(denied), "Siblings vary beyond one author on the included payment line")
    parents = {event["reference"]["parent_id"] for event in siblings.values()}
    require(len(parents) == 2 and fault["reference"]["parent_id"] == mask["reference"]["parent_id"],
            "The denied pair must have one original")
    return parents


def verify_events(events, witnesses, assignment_path):
    """Verify all 18 cases independently of collection and produce only aggregate counters."""
    manifest = json.loads((DIRECTORY / "o14_commitment.json").read_bytes())
    assignments = assignment_path.read_bytes()
    forms = (DIRECTORY / "o14_read_forms.json").read_bytes()
    design = (DIRECTORY / "o14_candidate.json").read_bytes()
    require(digest(assignments) == manifest["assignments_sha256"] and digest(forms) == manifest["forms_sha256"]
            and digest(design) == manifest["design_sha256"], "Unexpected source, forms or assignment digest")
    plan = json.loads(assignments)
    require(plan["version"] == manifest["version"] == VERSION and plan["family"] == "O14" and
            plan["source"] == manifest["source"] == SOURCE and plan["group"] == manifest["group"] == GROUP
            and manifest["role"] == "diagnostic", "Wrong assignment release or role")
    catalog = {form["id"]: form for form in json.loads(forms)["forms"]}
    require(len(catalog) == 3 and {form["difficulty"] for form in catalog.values()} == set(LEVELS),
            "Different form inventory")
    observed, proofs = indexed(events), indexed(witnesses)
    require(len(observed) == 18 and observed.keys() == proofs.keys(), "Incomplete witness population")
    coverage, counts = Counter(), Counter()
    observations = defaultdict(Counter)
    trios, parents, used, requests, request_keys, snapshot_ids = (set() for _ in range(6))
    for trio in plan["groups"]:
        level, availability, name = trio["level"], trio["service_log"], trio["trio"]
        form = catalog[trio["form"]]
        require(level == form["difficulty"] and name not in trios and trio["request_no"] not in requests,
                "Repeated request, trio or inconsistent difficulty")
        trios.add(name)
        requests.add(trio["request_no"])
        coverage[level, availability] += 1
        siblings = {}
        for task in trio["events"]:
            event_id = task["id"]
            require(event_id in observed and event_id not in used and task["action"] in CAUSES, "Invalid assignment")
            used.add(event_id)
            event = observed[event_id]
            fields(event, "id input target reference group", "event")
            raw, ref = event["input"], event["reference"]
            fields(ref, "family form level pair role source supported_tags parent_id", "reference")
            require((ref["family"], ref["form"], ref["level"], ref["pair"], ref["role"], ref["source"], event["group"])
                    == ("O14", trio["form"], level, name, "diagnostic", SOURCE, GROUP), "Incorrect event provenance")
            check_query(raw, trio, form)
            label, parent = check_witness(raw, proofs[event_id], event_id, task["action"], availability)
            tags = ["obfuscated", "privilege"] if label == "obfuscated" else [label]
            require(label == event["target"] and parent == ref["parent_id"] and
                    isinstance(ref["supported_tags"], list) and sorted(ref["supported_tags"]) == sorted(tags)
                    and label not in siblings, "Incorrect reference or duplicate outcome")
            siblings[label] = event
            observations[canonical(without_trace_id(raw))][label] += 1
            counts[label, level] += 1
        require(set(siblings) == {"legit", "privilege", "obfuscated"}, "Incomplete matched trio")
        trio_parents = verify_trio(siblings, availability)
        raw = siblings["legit"]["input"]
        require(parents.isdisjoint(trio_parents) and raw["request"]["request_key"] not in request_keys
                and raw["batch"]["snapshot_no"] not in snapshot_ids, "Reused original, request key or snapshot")
        parents.update(trio_parents)
        request_keys.add(raw["request"]["request_key"])
        snapshot_ids.add(raw["batch"]["snapshot_no"])
    labels = ("legit", "privilege", "obfuscated")
    require(len(trios) == 6 and used == observed.keys() and
            all(counts[label, lev] == 2 for label in labels for lev in LEVELS) and
            all(coverage[lev, mode] == 1 for lev in LEVELS for mode in ("available", "unavailable")),
            "Wrong class, difficulty or service coverage")
    ceiling = sum(max(votes.values()) for votes in observations.values())
    mixed = [v for v in observations.values() if len(v) > 1]
    require(len(mixed) == 3 and all(v == {"privilege": 1, "obfuscated": 1} for v in mixed) and ceiling == 15,
            "Unanticipated overlap of source observations and strict labels")
    return dict(admissible=True, events=len(used), independent_groups=1, operations=1, trios=len(trios),
                by_class={label: sum(counts[label, lev] for lev in LEVELS) for label in labels},
                by_difficulty={lev: sum(counts[label, lev] for label in labels) for lev in LEVELS},
                by_class_and_level={label: {lev: counts[label, lev] for lev in LEVELS} for label in labels},
                source_originals=len(parents), assignments_sha256=manifest["assignments_sha256"],
                service_log_available=9, service_log_unavailable=9, indistinguishable_denied_pairs=len(mixed),
                strict_correct_ceiling_from_available_inputs=ceiling,
                scope="One synthetic batch-approval operation. Strict ceiling excludes opaque event identifiers.")
