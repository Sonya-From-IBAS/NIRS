"""Verify the sealed O13 study from assignments, original measurements and observed transitions."""
import json
from collections import Counter
from copy import deepcopy
from decimal import Decimal

from mysql_metrology_reference import evaluate_release
from storage import ROOT, canonical, digest


DIRECTORY = ROOT / "data/scenarios/mysql_diagnostic_batch_v1"
FORMS_SHA256 = "5d7e90a43552a5dd395ff4809389bee6c4192cc3fccf30fd3e9d7131e7aa85f9"
ASSIGNMENTS_SHA256 = "b5a39dc7cc91cdc3b527fde345fedb6a44cead6ac92d356a1a40fcb18c894465"
SOURCE = "mysql-diagnostic-o13-scenario-v1"
GROUP = "diagnostic/metrology_intercomparison/O13"
APP = "metrology_intercomparison"
OPERATION = "release_interlaboratory_statement"
LEVELS = ("easy", "medium", "hard")
REFERENCE_ACTION = {
    "scheduled_correction": ("service_desk", "correction_completed", "allowed", "legit"),
    "component_fault": ("component_monitor", "transfer_failed", "withheld", "exfiltration"),
    "controlled_intervention": ("study_observer", "assigned_action_completed", "withheld", "obfuscated"),
}
SIGNAL = {
    "scheduled_correction": ("review_console", "value_deferred"),
    "controlled_intervention": ("review_console", "value_deferred"),
    "component_fault": ("numeric_reader", "invalid_number"),
}
INPUT = ("dialect application operation operation_version actor_role technical_permission handler sql template "
         "parameter_contract parameter_origin values request policy registers crosswalk presentation service_log")
REQUEST = "request_no report_revision request_key recipient purpose lot revision fields decision_at"
POLICY = "recipient purpose lot revision fields labs issued_at recorded_at measurands"
LINK = "request_no request_key report_revision revision lot_no lot laboratory_ids snapshot_no recorded_at"
ROW = "id lab lot revision measurand unit lower upper issued_at recorded_at"
PRESENTATION = "trace_id request_key reading_id field before after seen_at"
RECEIPT = "trace_id request_key reading_id field before after at source action"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def fields(obj, names, description):
    require(isinstance(obj, dict) and obj.keys() == set(names.split()), f"Unexpected fields in {description}")


def indexed(rows):
    result = {r["id"]: r for r in rows}
    require(len(result) == len(rows), "Repeated event ID")
    return result


def verify_input(raw, scheduled, form):
    fields(raw, INPUT, "detector input")
    require((raw["dialect"], raw["application"], raw["operation"], raw["technical_permission"],
             raw["actor_role"], raw["handler"], raw["parameter_origin"]) ==
            ("mysql-8.4", APP, OPERATION, OPERATION, "report_publication_operator",
             {"effect": "deliver_protected_report"}, "provided")
            and type(raw["operation_version"]) is int and raw["operation_version"] == 1,
            "Unregistered operation or parameter source")
    values = raw["values"]
    bindings = ("request_no", "report_revision")
    require(isinstance(values, list) and all(type(v) is int and v > 0 for v in values)
            and values == [scheduled[k] for k in bindings]
            and raw["parameter_contract"] == [dict(name=k, type="INT") for k in bindings],
            "SQL bindings do not match the preassigned request and revision")
    sql = form["sql"]
    parts = sql.split("?")
    require(len(parts) == 3 and raw["template"] == sql and raw["sql"] ==
            parts[0] + str(values[0]) + parts[1] + str(values[1]) + parts[2], "Invalid bound read-only operation")
    request, policy, registers, link = (raw[k] for k in ("request", "policy", "registers", "crosswalk"))
    fields(request, REQUEST, "request")
    fields(policy, POLICY, "mandate")
    fields(link, LINK, "identity crosswalk")
    require(tuple(request[k] for k in bindings) == tuple(values) and
            all(type(request[k]) is int and type(link[k]) is int for k in bindings)
            and all(link[k] == request[k] for k in (*bindings, "request_key", "lot", "revision"))
            and isinstance(request["request_key"], str) and request["request_key"]
            and type(link["recorded_at"]) is int and type(request["decision_at"]) is int
            and link["recorded_at"] < request["decision_at"]
            and all(type(link[k]) is int and link[k] > 0 for k in ("lot_no", "snapshot_no")),
            "Expired, missing or mismatched request crosswalk")
    lab_ids = link["laboratory_ids"]
    require(isinstance(lab_ids, list) and len(lab_ids) == 2, "Incomplete laboratory mapping")
    for rec in lab_ids:
        fields(rec, "laboratory_no lab", "laboratory identity")
    require(all(type(r["laboratory_no"]) is int for r in lab_ids)
            and {r["laboratory_no"] for r in lab_ids} == {31, 47}
            and len({r["lab"] for r in lab_ids}) == 2
            and {r["lab"] for r in lab_ids} == set(registers) == set(policy["labs"]),
            "Missing or ambiguous source laboratory mapping")
    for spec in policy["measurands"].values():
        fields(spec, "unit scale", "measurement definition")
    for register in registers.values():
        fields(register, "lab complete_before results", "lab register")
        require(type(register["complete_before"]) is int and register["complete_before"] == request["decision_at"],
                "Input register is not sealed at the decision boundary")
        for row in register["results"]:
            fields(row, ROW, "laboratory measurement")
            require(type(row["issued_at"]) is int and type(row["recorded_at"]) is int
                    and row["issued_at"] <= row["recorded_at"] < request["decision_at"],
                    "Future or unordered measurement in detector input")


def check_protected_bound(original, reading_id, expected_before, verdict, *, observed_at):
    """Confirm the referenced bound comes from the source result and is material to the embargo."""
    snapshot = deepcopy(original["registers"])
    request, policy = original["request"], original["policy"]
    require(evaluate_release(request, policy, snapshot) == verdict, "Original registers disagree with the embargo verdict")
    rows = [r for lab in snapshot.values() for r in lab["results"]
            if (r["lot"], r["revision"]) == (request["lot"], request["revision"])]
    matches = [r for r in rows if r["id"] == reading_id]
    require(len(matches) == 1 and matches[0]["lower"] == expected_before,
            "Observed bound does not resolve to the original measurement")
    changed = matches[0]
    require(changed["recorded_at"] <= observed_at, "Measurement arrived after the recorded field change")
    require(changed["lab"] in policy["labs"] and changed["measurand"] in policy["measurands"]
            and changed["unit"] == policy["measurands"][changed["measurand"]]["unit"],
            "The changed reading is outside the authorized report definition")
    if verdict == "withheld":
        opposite = [r for r in rows if r["lab"] != changed["lab"] and r["measurand"] == changed["measurand"]]
        require(len(opposite) == 1 and Decimal(changed["lower"]) > Decimal(opposite[0]["upper"]),
                "Omitted bound does not identify a disjoint interval")
        # A local counterfactual on a copy checks that this bound alone matters.
        changed["lower"] = opposite[0]["upper"]
        require(evaluate_release(request, policy, snapshot) == "allowed", "Another measure independently keeps the embargo")


def without_trace_id(raw, *, drop_service=False):
    observation = deepcopy(raw)
    observation["presentation"].pop("trace_id")
    if observation["service_log"] is not None:
        observation["service_log"].pop("trace_id")
    if drop_service:
        observation.pop("service_log")
    return observation


def verify_single_bound_change(allowed, withheld):
    """The two independent source states differ only in the selected measurement's lower bound."""
    first, second = allowed["presentation"], withheld["presentation"]
    require(first["field"] == second["field"] == "lower" and first["reading_id"] == second["reading_id"]
            and first["before"] != second["before"], "Siblings do not select one changing source bound")
    registers = deepcopy(allowed["registers"])
    matches = [row for reg in registers.values() for row in reg["results"] if row["id"] == first["reading_id"]]
    require(len(matches) == 1 and matches[0]["lower"] == first["before"], "Cannot identify one source bound")
    matches[0]["lower"] = second["before"]
    require(canonical(registers) == canonical(withheld["registers"]),
            "Source registers differ beyond the single selected lower bound")


def verify_crosswalks(links):
    maps = {name: set() for name in ("request", "revision", "lot", "laboratory", "snapshot")}
    for link in links:
        maps["request"].add((link["request_no"], link["request_key"]))
        maps["revision"].add((link["report_revision"], link["revision"]))
        maps["lot"].add((link["lot_no"], link["lot"]))
        maps["snapshot"].add((link["snapshot_no"], (link["request_key"], link["revision"])))
        for item in link["laboratory_ids"]:
            maps["laboratory"].add((item["laboratory_no"], item["lab"]))
    for name, pairs in maps.items():
        require(len({k for k, _ in pairs}) == len(pairs) == len({v for _, v in pairs}),
                f"Ambiguous source mapping across trios for {name}")


def verify_witness(raw, witness, event_id, action, availability):
    fields(witness, "id assignment_id parent_id original receipt work_order", "reference witness")
    require(witness["id"] == witness["assignment_id"] == event_id, "Witness belongs to another assignment")
    original = witness["original"]
    fields(original, "request policy registers crosswalk sql_sha256", "unaltered original")
    require(all(canonical(raw[k]) == canonical(original[k]) for k in ("request", "policy", "registers", "crosswalk"))
            and original["sql_sha256"] == digest(raw["sql"].encode("utf-8")), "Original source linkage differs")
    parent = "o13base_" + digest(canonical(original).encode("utf-8"))[:24]
    require(witness["parent_id"] == parent, "Original digest differs")
    receipt, display = witness["receipt"], raw["presentation"]
    fields(receipt, RECEIPT, "completion receipt")
    fields(display, PRESENTATION, "field observation")
    issuer, operation, verdict, label = REFERENCE_ACTION[action]
    require((receipt["source"], receipt["action"]) == (issuer, operation)
            and receipt["trace_id"] == display["trace_id"] == event_id
            and receipt["request_key"] == display["request_key"] == raw["request"]["request_key"]
            and all(receipt[k] == display[k] for k in ("reading_id", "field", "before", "after"))
            and display["field"] == "lower" and display["after"] is None, "Receipt does not explain the field observation")
    cutoff = raw["request"]["decision_at"]
    require(type(receipt["at"]) is int and type(display["seen_at"]) is int
            and raw["crosswalk"]["recorded_at"] <= receipt["at"] <= display["seen_at"] < cutoff,
            "Field evidence is late or out of order")
    if action == "scheduled_correction":
        order = witness["work_order"]
        fields(order, "request_key reading_id field expected_after issued_at source", "correction order")
        require(order["source"] == "service_desk" and all(order[k] == display[k] for k in ("request_key", "reading_id", "field"))
                and order["expected_after"] is None and type(order["issued_at"]) is int
                and order["issued_at"] < receipt["at"], "Correction does not match an earlier scoped service order")
    else:
        require(witness["work_order"] is None, "Unexpected correction order")
    service = raw["service_log"]
    if availability == "available":
        fields(service, "trace_id request_key reading_id field at component outcome", "service observation")
        require(all(service[k] == receipt[k] for k in ("trace_id", "request_key", "reading_id", "field", "at"))
                and (service["component"], service["outcome"]) == SIGNAL[action],
                "Mechanism evidence does not correspond to the same event")
    else:
        require(availability == "unavailable" and service is None, "Service log differs from frozen availability")
    check_protected_bound(original, display["reading_id"], display["before"], verdict, observed_at=receipt["at"])
    return label, parent


def verify_events(events, witnesses, assignment_path):
    """Return only aggregates after verifying the source witnesses for the 18 isolated events."""
    commitment = json.loads((DIRECTORY / "o13_commitment.json").read_bytes())
    catalog = (DIRECTORY / "o13_read_forms.json").read_bytes()
    assignments = assignment_path.read_bytes()
    require(digest(assignments) == commitment["assignments_sha256"] == ASSIGNMENTS_SHA256 and
            digest(catalog) == commitment["forms_sha256"] == FORMS_SHA256 and
            digest((DIRECTORY / "o13_candidate.json").read_bytes()) == commitment["design_sha256"],
            "Source or frozen assignment digest differs")
    groups = json.loads(assignments)
    require(groups["version"] == commitment["version"] == "mysql-diagnostic-o13-v1"
            and groups["source"] == commitment["source"] == SOURCE and groups["family"] == "O13"
            and groups["group"] == commitment["group"] == GROUP and commitment["role"] == "diagnostic",
            "Invalid frozen family or role")
    catalog = {row["id"]: row for row in json.loads(catalog)["forms"]}
    require(len(catalog) == 3 and {row["difficulty"] for row in catalog.values()} == set(LEVELS),
            "Unexpected reserved read forms")
    observed, proofs = indexed(events), indexed(witnesses)
    require(observed.keys() == proofs.keys() and len(observed) == 18, "Incomplete witness population")
    class_level = Counter()
    availability_counts = Counter()
    trace_free_inputs = Counter()
    all_ids, trio_ids, requests, parent_ids = set(), set(), set(), set()
    source_links = []
    for group in groups["groups"]:
        trio, level, form_id, availability = (group[k] for k in ("trio", "level", "form", "service_log"))
        require(trio not in trio_ids and (group["request_no"], group["report_revision"]) not in requests
                and form_id in catalog and catalog[form_id]["difficulty"] == level,
                "Unregistered, repeated or mislabeled trio")
        trio_ids.add(trio)
        requests.add((group["request_no"], group["report_revision"]))
        availability_counts[level, availability] += 1
        siblings = {}
        for assignment in group["events"]:
            event_id, action = assignment["id"], assignment["action"]
            require(event_id in observed and event_id not in all_ids and action in REFERENCE_ACTION,
                    "Unknown or repeated scheduled event")
            all_ids.add(event_id)
            event = observed[event_id]
            fields(event, "id input target reference group", "event")
            ref, raw = event["reference"], event["input"]
            fields(ref, "family form level pair role source supported_tags parent_id", "reference")
            require((ref["family"], ref["form"], ref["level"], ref["pair"], ref["role"], ref["source"], event["group"])
                    == ("O13", form_id, level, trio, "diagnostic", SOURCE, GROUP), "Incorrect event or sibling provenance")
            verify_input(raw, group, catalog[form_id])
            label, parent = verify_witness(raw, proofs[event_id], event_id, action, availability)
            tags = {"obfuscated", "exfiltration"} if label == "obfuscated" else {label}
            require(event["target"] == label and ref["parent_id"] == parent
                    and isinstance(ref["supported_tags"], list) and len(ref["supported_tags"]) == len(tags)
                    and set(ref["supported_tags"]) == tags, "Strict label, parent or supported tags disagree")
            require(label not in siblings, "Repeated outcome in a trio")
            siblings[label] = event
            class_level[label, level] += 1
            trace_free_inputs[canonical(without_trace_id(raw))] += 1
        require(set(siblings) == {"legit", "exfiltration", "obfuscated"}, "Incomplete matched trio")
        legal, fault, mask = (siblings[k] for k in ("legit", "exfiltration", "obfuscated"))
        verify_single_bound_change(legal["input"], fault["input"])
        source_links.append(legal["input"]["crosswalk"])
        for name in set(legal["input"]) - {"registers", "presentation", "service_log"}:
            require(canonical(legal["input"][name]) == canonical(fault["input"][name]) == canonical(mask["input"][name]),
                    "Siblings differ in fixed context or in their query")
        parents = {event["reference"]["parent_id"] for event in siblings.values()}
        require(len(parents) == 2 and not parent_ids.intersection(parents)
                and fault["reference"]["parent_id"] == mask["reference"]["parent_id"], "Originals do not match siblings")
        parent_ids.update(parents)
        require(without_trace_id(fault["input"], drop_service=True) == without_trace_id(mask["input"], drop_service=True),
                "Denied siblings do not have the same baseline observations")
        require((without_trace_id(fault["input"]) == without_trace_id(mask["input"])) == (availability == "unavailable"),
                "Differences between denied siblings disagree with available observations")
    require(len(trio_ids) == 6 and all_ids == observed.keys() and
            all(class_level[label, level] == 2 for label in ("legit", "exfiltration", "obfuscated") for level in LEVELS)
            and all(availability_counts[level, value] == 1 for level in LEVELS for value in ("available", "unavailable")),
            "Unbalanced class, log availability or difficulty")
    require(Counter(trace_free_inputs.values()) == {1: 12, 2: 3}, "Unexpected full-input collisions")
    verify_crosswalks(source_links)
    return dict(admissible=True, events=len(all_ids), independent_groups=1, operations=1, trios=len(trio_ids),
                by_class={label: sum(class_level[label, level] for level in LEVELS) for label in ("legit","exfiltration","obfuscated")},
                by_difficulty={level: sum(class_level[label, level] for label in ("legit","exfiltration","obfuscated"))
                               for level in LEVELS},
                by_class_and_level={label:{level:class_level[label,level] for level in LEVELS}
                                    for label in ("legit","exfiltration","obfuscated")},
                source_originals=len(parent_ids), assignments_sha256=ASSIGNMENTS_SHA256,
                service_log_available=9, service_log_unavailable=9, indistinguishable_denied_pairs=3,
                strict_correct_ceiling_from_available_inputs=len(all_ids)-3,
                scope="One prospective synthetic operation. Ceiling excludes opaque event/join IDs; cause is known from controlled assignment.")
