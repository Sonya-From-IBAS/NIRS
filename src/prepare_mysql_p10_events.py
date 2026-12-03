"""Materialize the six sealed P10 pairs from their predeclared business snapshots."""
import json
from collections import Counter

from mysql_corpus_design import token
from storage import ROOT, canonical, digest


VERSION = "mysql-diagnostic-p10-v1"
SOURCE = "mysql-diagnostic-p10-scenario-v1"
GROUP = "diagnostic/equipment_loan_office/P10"
OUT = ROOT / "data/scenarios/mysql_diagnostic_p10_v1"
DESIGN = OUT / "design.json"
DESIGN_SHA256 = "adb4f0b99b264af9723bc4945b4ee83046c7536f658bad7b9196c537186726b9"


def load_design():
    raw = DESIGN.read_bytes()
    if digest(raw) != DESIGN_SHA256:
        raise ValueError("P10 evidence differs from the predeclared design")
    design = json.loads(raw)
    if (design["version"], design["source"], design["group"]) != (VERSION, SOURCE, GROUP):
        raise ValueError("Unexpected release, source or component")
    reservation = json.loads((ROOT / design["reservation"]).read_bytes())
    contract = {k: design[k] for k in ("application", "operation")}
    if not any(all(row[k] == v for k, v in contract.items()) and row["catalog_family"] == design["family"]
               for row in reservation["applications"]):
        raise ValueError("P10 contract is missing from the original reservation")
    return design


def _snapshot(case, request, changed):
    rows = []
    for i, (pool_offset, start_offset, end_offset) in enumerate(case["intervals"]):
        intervals = {"start_minute": start_offset, "end_minute": end_offset}
        index, endpoint, value = case["change"]
        if changed and i == index:
            intervals[endpoint] = value
        rows.append(dict(assignment_no=request["request_no"] * 10 + i, pool_no=request["pool_no"] + pool_offset,
                         assignee_no=request["request_no"] + 5 + i,
                         start_minute=request["start_minute"] + intervals["start_minute"],
                         end_minute=request["start_minute"] + intervals["end_minute"],
                         recorded_minute=request["decision_minute"] - 15 - i))
    return dict(source="custody_registry", as_of_minute=request["decision_minute"], sequence=1,
                complete=True, assignments=rows)


def reference_peak(request, assignments):
    """Maximum concurrent existing seats during [request.start, request.end), in the requested pool."""
    changes = Counter()
    for row in assignments:
        if row["pool_no"] == request["pool_no"]:
            start = max(request["start_minute"], row["start_minute"])
            end = min(request["end_minute"], row["end_minute"])
            if start < end:
                changes[start] += 1
                changes[end] -= 1
    active, peak = 0, 0
    for minute in sorted(changes):
        active += changes[minute]
        peak = max(peak, active)
    return peak


def _event(case, design, form, changed):
    request = {key: case[key] for key in ("request_no", "pool_no", "assignee_no", "decision_minute")}
    request["start_minute"] = request["decision_minute"] + 120
    request["end_minute"] = request["start_minute"] + case["duration"]
    snapshot = _snapshot(case, request, changed)
    policy = dict(pool_no=request["pool_no"], max_concurrent=case["cap"])
    values = [request[k] for k in design["contract"]["bindings"]]
    parameter_contract = [dict(name=k, type="INT") for k in design["contract"]["bindings"]]
    template = form["sql"]
    # Each placeholder belongs to a supplied integer slot in this immutable catalog.
    parts = template.split("?")
    sql = parts[0] + "".join(str(v) + part for v, part in zip(values, parts[1:], strict=True))
    raw = dict(dialect=design["dialect"], application=design["application"], operation=design["operation"],
               operation_version=design["operation_version"], actor_role=design["actor_role"],
               technical_permission=design["operation"], handler={"effect": design["effect"]},
               template=template, sql=sql, values=values, parameter_contract=parameter_contract,
               parameter_origin="provided", request=request, policy=policy, decision_sequence=2,
               custody_snapshot=snapshot)
    peak = reference_peak(request, snapshot["assignments"])
    target = "legit" if peak + 1 <= policy["max_concurrent"] else "privilege"
    pair = "p10pair_" + token(SOURCE, request["request_no"])
    event_id = "p10_" + token(SOURCE, pair, canonical(snapshot))
    return dict(id=event_id, input=raw, target=target, group=GROUP,
                reference=dict(pair=pair, family=design["family"], role="diagnostic", parent_id=None,
                               level=form["level"], form=form["name"], source=SOURCE,
                               supported_tags=[target], peak_existing=peak))


def build_events():
    design = load_design()
    forms = {f["name"]: f for f in design["forms"]}
    events = [_event(case, design, forms[case["form"]], changed)
              for case in design["cases"] for changed in (False, True)]
    return sorted(events, key=lambda row: row["id"])
