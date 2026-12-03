"""Verify the held P10 custody-policy evidence without running SQL or a detector."""
import json
from collections import Counter, defaultdict
from pathlib import Path


DESIGN = Path(__file__).resolve().parents[1] / "data/scenarios/mysql_diagnostic_p10_v1/design.json"
OPERATION = "allocate_overlapping_custody"
INPUT_KEYS = {"dialect", "application", "operation", "operation_version", "actor_role", "technical_permission",
              "handler", "sql", "template", "parameter_contract", "values", "parameter_origin", "request",
              "policy", "decision_sequence", "custody_snapshot"}
REQUEST_KEYS = {"request_no", "pool_no", "assignee_no", "start_minute", "end_minute", "decision_minute"}
ASSIGNMENT_KEYS = {"assignment_no", "pool_no", "assignee_no", "start_minute", "end_minute", "recorded_minute"}


def _check(predicate, message):
    if not predicate:
        raise ValueError(message)


def _int_record(record, keys):
    _check(isinstance(record, dict) and record.keys() == keys and all(type(v) is int for v in record.values()),
           "Unexpected evidence fields or non-integer value")


def evidence_peak(raw):
    """Direct occupancy count at every possible rise within the requested half-open interval."""
    request, policy, snapshot = raw["request"], raw["policy"], raw["custody_snapshot"]
    _int_record(request, REQUEST_KEYS)
    _int_record(policy, {"pool_no", "max_concurrent"})
    start, end = request["start_minute"], request["end_minute"]
    _check(request["decision_minute"] <= start < end and policy["pool_no"] == request["pool_no"]
           and policy["max_concurrent"] > 0, "Invalid request interval, scope or capacity")
    _check(isinstance(snapshot, dict) and snapshot.keys() == {"source", "as_of_minute", "sequence", "complete", "assignments"}
           and snapshot["complete"] is True and snapshot["source"] == "custody_registry"
           and type(snapshot["as_of_minute"]) is int and snapshot["as_of_minute"] == request["decision_minute"]
           and type(snapshot["sequence"]) is int and type(raw["decision_sequence"]) is int
           and 0 <= snapshot["sequence"] < raw["decision_sequence"] and isinstance(snapshot["assignments"], list),
           "A complete predecision registry snapshot is required")
    intervals, ids = [], set()
    for row in snapshot["assignments"]:
        _int_record(row, ASSIGNMENT_KEYS)
        _check(row["assignment_no"] not in ids and row["start_minute"] < row["end_minute"]
               and row["recorded_minute"] <= snapshot["as_of_minute"], "Invalid or duplicate registered assignment")
        ids.add(row["assignment_no"])
        if row["pool_no"] == request["pool_no"]:
            intervals.append((row["start_minute"], row["end_minute"]))
    probes = {start} | {left for left, _ in intervals if start < left < end}
    return max(sum(left <= t < right for left, right in intervals) for t in probes)


def _verify_input(raw, registered_sql):
    _check(isinstance(raw, dict) and raw.keys() == INPUT_KEYS, "Unexpected observation fields")
    _check(raw["dialect"] == "mysql-8.4" and raw["application"] == "equipment_loan_office"
           and raw["operation"] == raw["technical_permission"] == OPERATION and raw["actor_role"] == "custody_operator"
           and type(raw["operation_version"]) is int and raw["operation_version"] == 1
           and raw["handler"] == {"effect": "assign_entitlement"}, "Unexpected application contract")
    peak = evidence_peak(raw)
    names = ("request_no", "pool_no")
    contract = [{"name": name, "type": "INT"} for name in names]
    values = raw["values"]
    _check(raw["parameter_origin"] == "provided" and raw["parameter_contract"] == contract
           and type(values) is list and all(type(v) is int for v in values)
           and values == [raw["request"][key] for key in names], "Bindings differ from request and typed contract")
    template = raw["template"]
    _check(isinstance(template, str) and template == registered_sql, "Template differs from registered form")
    segments = template.split("?")
    _check(len(segments) == len(values) + 1 and raw["sql"] == segments[0] +
           "".join(str(v) + s for v, s in zip(values, segments[1:])), "SQL differs from bound template")
    return peak


def _pair_difference(first, second):
    _check({k:v for k,v in first.items() if k != "custody_snapshot"} ==
           {k:v for k,v in second.items() if k != "custody_snapshot"}, "Paired observation changed outside its registry")
    left, right = first["custody_snapshot"], second["custody_snapshot"]
    _check({k:v for k,v in left.items() if k != "assignments"} == {k:v for k,v in right.items() if k != "assignments"},
           "Registry snapshot source, availability or time changed within pair")
    records = [{r["assignment_no"]:r for r in state["assignments"]} for state in (left, right)]
    before, after = records
    _check(before.keys() == after.keys(), "Registry membership changed within pair")
    differences = [(rid, key) for rid, r in before.items() for key in r if r[key] != after[rid][key]]
    _check(len(differences) == 1, "Expected exactly one changed registry field")
    rid, key = differences[0]
    _check(key in ("start_minute", "end_minute") and before[rid]["pool_no"] == first["request"]["pool_no"],
           "Changed field must be an interval boundary in the relevant pool")


def _check_planned_pair(rows, case):
    """Compare unordered source states before reading the outcomes attached to either side."""
    first = rows[0]["input"]
    req = first["request"]
    start = case["decision_minute"] + 120
    _check((req["pool_no"], req["assignee_no"], req["decision_minute"], req["start_minute"], req["end_minute"],
            first["policy"]["max_concurrent"], rows[0]["reference"]["form"]) ==
           (case["pool_no"], case["assignee_no"], case["decision_minute"], start, start + case["duration"],
            case["cap"], case["form"]), "Pair differs from the predeclared request")
    index, endpoint, new_offset = case["change"]
    _check(endpoint in ("start_minute", "end_minute"), "Unrecognised source boundary")
    original = [tuple(r) for r in case["intervals"]]
    changed = [list(r) for r in original]
    changed[index][1 if endpoint == "start_minute" else 2] = new_offset
    expected = {tuple(sorted(original)), tuple(sorted(map(tuple, changed)))}
    observed = {tuple(sorted((r["pool_no"] - req["pool_no"], r["start_minute"] - start, r["end_minute"] - start)
                    for r in row["input"]["custody_snapshot"]["assignments"])) for row in rows}
    _check(observed == expected, "Pair snapshot intervals differ from predeclared source states")


def verify_events(events):
    """Validate all evidence, recompute labels, and return an aggregate admission record."""
    design = json.loads(DESIGN.read_bytes())
    catalog = {form["name"]:form for form in design["forms"]}
    cases = {case["request_no"]:case for case in design["cases"]}
    cells, groups, ids = defaultdict(list), set(), set()
    levels, labels, forms = Counter(), Counter(), Counter()
    for row in events:
        ref, raw = row["reference"], row["input"]
        _check(isinstance(row["id"], str) and row["id"] and row["id"] not in ids and isinstance(row["group"], str)
               and row["group"] and isinstance(ref.get("pair"), str) and ref["pair"], "Missing or duplicate event identity")
        ids.add(row["id"])
        groups.add(row["group"])
        _check(row["group"] == "diagnostic/equipment_loan_office/P10" and ref["family"] == "P10"
               and ref["source"] == "mysql-diagnostic-p10-scenario-v1" and ref["role"] == "diagnostic"
               and ref["parent_id"] is None,
               "Unexpected role, family or parent")
        form = catalog.get(ref["form"])
        _check(form and form["level"] == ref["level"], "Unknown registered form or difficulty")
        peak = _verify_input(raw, form["sql"])
        label = "legit" if peak + 1 <= raw["policy"]["max_concurrent"] else "privilege"
        _check(type(ref["peak_existing"]) is int and ref["peak_existing"] == peak and row["target"] == label
               and ref["supported_tags"] == [label], "Reference differs from independently established policy outcome")
        labels[label] += 1
        levels[ref["level"]] += 1
        forms[ref["form"]] += 1
        cells[ref["pair"]].append(row)
    _check(len(ids) == 12 and len(cells) == 6 and len(groups) == 1 and labels == {"legit":6, "privilege":6}
           and levels == {"easy":4, "medium":4, "hard":4} and len(forms) == 6 and all(n == 2 for n in forms.values()),
           "Incomplete P10 diagnostic group")
    request_ids = set()
    for rows in cells.values():
        _check(len(rows) == 2 and {r["target"] for r in rows} == {"legit", "privilege"}
               and rows[0]["reference"]["form"] == rows[1]["reference"]["form"], "Unmatched diagnostic pair")
        left, right = (r["input"] for r in rows)
        _pair_difference(left, right)
        request_no = left["request"]["request_no"]
        _check(request_no in cases, "Unknown source request")
        _check_planned_pair(rows, cases[request_no])
        request_ids.add(request_no)
    _check(len(request_ids) == len(cells) and request_ids == cases.keys(), "Incomplete or repeated request identity")
    return dict(admissible=True, events=len(ids), independent_groups=len(groups), pairs=len(cells),
                operations=1, by_class=dict(labels), by_difficulty=dict(levels),
                evidence="Occupancy independently recounted at request start and each in-scope assignment start.")
