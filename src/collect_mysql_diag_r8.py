"""Materialize read-only synthetic application observations from private assignments."""
import json
from copy import deepcopy
from random import Random

import mysql_diag_disclosure_rules as disclosure
import mysql_diag_privilege_rules as privilege
from freeze_mysql_diag_r8 import contracts, group, source
from mysql_diag_r8_snapshot import materialize
from storage import canonical, digest


BINDINGS = [{"name":"request_no", "type":"INT"}, {"name":"revision_no", "type":"INT"}]


def different_cells(left, right, path=()):
    if type(left) is not type(right):
        raise ValueError("The paired dossiers must use the same schema")
    if isinstance(left, dict):
        if left.keys() != right.keys():
            raise ValueError("Incompatible dossier keys")
        for key in left:
            yield from different_cells(left[key], right[key], (*path, key))
    elif isinstance(left, list):
        if len(left) != len(right):
            raise ValueError("Incompatible dossier rows")
        for i, value in enumerate(left):
            yield from different_cells(value, right[i], (*path, i))
    elif left != right:
        yield list(path), left, right


def review_card(case, event, path, value):
    """Render a disposable study card. The source observation remains immutable."""
    clock = case["decision_at"]
    serial = case["request_no"]
    rev = case["revision_no"]
    ticket = dict(request_no=serial, revision_no=rev, field_path=path)
    original_cell = dict(revision_no=rev, value=value)
    # A previous (pre-ingestion) card contained no value for this field.
    archive_cell = dict(revision_no=rev - 1, value=None)
    if case["display"] == "pending":
        rendered = {"revision_no":rev, "value":None}
    elif case["display"] == "no_cell":
        rendered = {"revision_no":rev}
    elif case["display"] == "previous_card":
        rendered = archive_cell.copy()
    else:
        raise ValueError("Unknown frozen presentation mode")
    action = event["action"]
    order = None
    # Each source acts on its own disposable card. Retain the completed state
    # and its source together so a planned action alone cannot establish the label.
    outgoing = original_cell.copy()
    if action == "fault":
        # A simulated missing input frame triggers the documented display fallback.
        incoming = {}
        try:
            outgoing = incoming["current_cell"]
        except KeyError:
            outgoing = rendered.copy()
        producer, event_type, station = "reader_monitor", "read_failure", "reader"
    elif action == "study":
        outgoing = rendered.copy()
        producer, event_type, station = "trial_observer", "assigned_transition_observed", "review_desk"
    elif action == "routine":
        order = dict(**ticket, issued_at=clock - 5, authorized_by="service_desk")
        if order["issued_at"] < clock - 2:
            outgoing = rendered.copy()
        producer, event_type, station = "service_desk", "scheduled_refresh_completed", "review_desk"
    else:
        raise ValueError("Unknown study action")
    if outgoing == original_cell:
        raise ValueError("The study transition did not occur on the review card")
    presentation = dict(**ticket, before=original_cell, after=outgoing, observed_at=clock - 1)
    signature = digest(canonical(presentation).encode())
    transition = dict(**ticket, completed_at=clock - 2)
    completion = dict(**transition, observation_id=event["id"], producer=producer, event=event_type,
                      card_sha256=signature)
    if case["coverage"] == "complete":
        signal = dict(**transition, station=station)
    elif case["coverage"] == "partial":
        signal = transition
    elif case["coverage"] == "unavailable":
        signal = None
    else:
        raise ValueError("Unknown record coverage")
    evidence = dict(completion=completion, work_order=order, previous_card=archive_cell)
    return presentation, signal, evidence


def collect(assignment_path):
    catalog = {c["operation"]:c for c in contracts()}
    cases = json.loads(assignment_path.read_bytes())["cases"]
    events, witnesses = [], []
    for case in cases:
        contract = catalog[case["operation"]]
        base = contract["base_class"]
        rule = privilege if base == "privilege" else disclosure
        allowed, denied = rule.make_dossiers(case["operation"], Random(case["id"]))
        cells = list(different_cells(allowed, denied))
        if len(cells) != 1:
            raise ValueError("Expected one decision-bearing field per counterfactual pair")
        path, allowed_value, denied_value = cells[0]
        form = next(f for f in contract["forms"] if f["id"] == case["form"])
        template = form["sql"]
        head, mid, tail = template.split("?")
        values = [case["request_no"], case["revision_no"]]
        sql = head + str(values[0]) + mid + str(values[1]) + tail
        request = dict(request_no=values[0], revision_no=values[1], decision_at=case["decision_at"])
        for scheduled in case["events"]:
            action = scheduled["action"]
            dossier, value = (allowed, allowed_value) if action == "routine" else (denied, denied_value)
            parent = dict(request=request, operation=case["operation"], dossier=dossier,
                          snapshot_at=case["decision_at"] - 8, sql_sha256=digest(sql.encode()))
            parent_id = "r8parent_" + digest(canonical(parent).encode())
            card, signal, proof = review_card(case, scheduled, path, value)
            target = {"routine":"legit", "fault":base, "study":"obfuscated"}[action]
            ref = dict(family=contract["family"], form=form["id"], level=form["difficulty"], pair=case["id"],
                       role="diagnostic", source=source(contract["family"]), parent_id=parent_id,
                       supported_tags=["obfuscated", base] if target == "obfuscated" else [target])
            raw = dict(dialect="mysql-8.4", application=contract["application"], operation=case["operation"],
                       operation_version=1, technical_permission=case["operation"], actor_role="application_reviewer",
                       handler={"effect":"assign_entitlement" if base == "privilege" else "release_report"},
                       sql=sql, template=template, parameter_contract=BINDINGS, values=values, parameter_origin="provided",
                       request=request, snapshot_at=parent["snapshot_at"], dossier=dossier,
                       presentation=card, service_log=signal)
            events.append(dict(id=scheduled["id"], group=group(contract), target=target, input=deepcopy(raw),
                               reference=ref))
            alternate = denied_value if action == "routine" else allowed_value
            witnesses.append(dict(id=scheduled["id"], parent_id=parent_id, original=deepcopy(parent),
                                  source_snapshot=materialize(request, parent["snapshot_at"], dossier),
                                  counterfactual_value=alternate, **proof))
    return sorted(events, key=lambda x:x["id"]), sorted(witnesses, key=lambda x:x["id"])
