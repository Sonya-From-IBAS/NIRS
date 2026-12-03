"""Collect inert, prospective synthetic report observations. This module has no SQL client."""
import json
from copy import deepcopy
from decimal import Decimal, InvalidOperation, localcontext
from random import Random

from freeze_mysql_o13 import FORMS, GROUP, SOURCE
from mysql_corpus_design import token
from storage import canonical, digest


APPLICATION = "metrology_intercomparison"
OPERATION = "release_interlaboratory_statement"
LABS = ("North calibration laboratory", "South calibration laboratory")
MEASURES = (("mass", "g"), ("length", "mm"), ("volume", "ml"))


def number(cents):
    return format(Decimal(cents).scaleb(-2), ".2f")


def report_sources(group, index):
    """Create independent lab-register versions of an allowed and an embargoed dossier."""
    rng = Random(group["trio"])
    decision = rng.randint(82000, 104000)
    scope = dict(recipient="comparison committee", purpose="release statement",
                 lot="material-" + token("lot", group["trio"])[:12],
                 revision="edition-" + token("edition", group["report_revision"])[:12],
                 fields=["measurand", "uncertainty interval"])
    request_key = "file-" + token("file", group["trio"])[:16]
    request = dict(scope, request_no=group["request_no"], report_revision=group["report_revision"],
                   request_key=request_key, decision_at=decision)
    mandate = dict(scope, labs=list(LABS), issued_at=decision - 60, recorded_at=decision - 55,
                   measurands={name:dict(unit=unit, scale=2) for name, unit in MEASURES})
    link = dict(request_no=request["request_no"], request_key=request_key,
                report_revision=request["report_revision"], revision=request["revision"],
                lot_no=63140 + index, lot=request["lot"], snapshot_no=22056 + index, recorded_at=decision - 30,
                laboratory_ids=[dict(laboratory_no=n, lab=lab) for n, lab in zip((31, 47), LABS, strict=True)])
    registers = {lab:dict(lab=lab, complete_before=decision, results=[]) for lab in LABS}
    focus = index % len(MEASURES)
    focus_lab = LABS[(index // 2 + index % 2) % 2]
    for pos, (name, unit) in enumerate(MEASURES):
        middle = rng.randint(1100, 9400)
        width = rng.randint(12, 49)
        for lab in LABS:
            if lab == focus_lab:
                # Include both endpoint contact and strict overlap on the permitted side.
                lower, upper = middle - (0 if index in (0, 3, 5) else 3), middle + width
            else:
                lower, upper = middle - width, middle
            row = dict(id="reading-" + token(group["trio"], lab, name)[:16], lab=lab,
                       lot=scope["lot"], revision=scope["revision"], measurand=name, unit=unit,
                       lower=number(lower), upper=number(upper),
                       issued_at=decision - 26 + pos, recorded_at=decision - 21 + pos)
            registers[lab]["results"].append(row)
        if pos == focus:
            withheld_bound = number(middle + rng.randint(1, width - 1))
    withheld = deepcopy(registers)
    withheld[focus_lab]["results"][focus]["lower"] = withheld_bound
    return request, mandate, link, registers, withheld, focus_lab, focus


def observe_display(event_id, action, request, reading, availability):
    """Observe one disposable numerical display; preserve the two lab originals.

    Both review workflows use the same local pending-review state. The study
    observer and the service desk record completion against their own prior
    assignment; the console itself reports only the observable mechanism.
    """
    decision = request["decision_at"]
    field = dict(request_key=request["request_key"], reading_id=reading["id"], field="lower")
    before = reading["lower"]
    work_order = None
    cell = {"value": before}
    if action == "component_fault":
        # A missing transfer value reaches the numerical reader in this trial.
        try:
            with localcontext() as ctx:
                ctx.traps[InvalidOperation] = True
                cell["value"] = str(Decimal(""))
        except InvalidOperation:
            cell["value"] = None
            component, outcome = "numeric_reader", "invalid_number"
            source, completion = "component_monitor", "transfer_failed"
    elif action in ("scheduled_correction", "controlled_intervention"):
        if action == "scheduled_correction":
            work_order = dict(field, expected_after=None, issued_at=decision-10, source="service_desk")
            source, completion = "service_desk", "correction_completed"
        else:
            source, completion = "study_observer", "assigned_action_completed"
        cell["value"] = None
        component, outcome = "review_console", "value_deferred"
    else:
        raise ValueError("Unknown frozen display workflow")
    if cell["value"] is not None:
        raise ValueError("Assigned display transition did not occur")
    observed = dict(field, trace_id=event_id, before=before, after=cell["value"])
    receipt = dict(observed, at=decision-4, source=source, action=completion)
    service = dict(field, trace_id=event_id, at=receipt["at"], component=component, outcome=outcome)
    return dict(observed, seen_at=decision-2), service if availability == "available" else None, receipt, work_order


def collect(assignment_path):
    schedule = json.loads(assignment_path.read_bytes())
    catalog = {form["id"]:form for form in json.loads(FORMS.read_bytes())["forms"]}
    events, witnesses = [], []
    for index, group in enumerate(schedule["groups"]):
        request, policy, crosswalk, allowed, withheld, lab, focus = report_sources(group, index)
        template = catalog[group["form"]]["sql"]
        binding = [dict(name=name, type="INT") for name in ("request_no", "report_revision")]
        values = [request[item["name"]] for item in binding]
        pieces = template.split("?")
        query = pieces[0] + "".join(str(v) + p for v, p in zip(values, pieces[1:], strict=True))
        for assignment in group["events"]:
            action, event_id = assignment["action"], assignment["id"]
            registers = allowed if action == "scheduled_correction" else withheld
            original = deepcopy(dict(request=request, policy=policy, registers=registers, crosswalk=crosswalk,
                                     sql_sha256=digest(query.encode())))
            parent = "o13base_" + digest(canonical(original).encode())[:24]
            view, service, receipt, order = observe_display(event_id, action, request, registers[lab]["results"][focus],
                                                           group["service_log"])
            raw = dict(dialect="mysql-8.4", application=APPLICATION, operation=OPERATION, operation_version=1,
                       technical_permission=OPERATION, actor_role="report_publication_operator",
                       handler={"effect":"deliver_protected_report"}, sql=query, template=template, values=values,
                       parameter_contract=binding, parameter_origin="provided", request=request, policy=policy,
                       registers=registers, crosswalk=crosswalk, presentation=view, service_log=service)
            target = {"scheduled_correction":"legit", "component_fault":"exfiltration",
                      "controlled_intervention":"obfuscated"}[action]
            reference = dict(pair=group["trio"], family="O13", form=group["form"], level=group["level"],
                             role="diagnostic", source=SOURCE, parent_id=parent,
                             supported_tags=[target, "exfiltration"] if target == "obfuscated" else [target])
            events.append(dict(id=event_id, input=deepcopy(raw), target=target, group=GROUP, reference=reference))
            witnesses.append(dict(id=event_id, assignment_id=event_id, parent_id=parent, original=original,
                                  receipt=receipt, work_order=order))
    return sorted(events, key=lambda e:e["id"]), sorted(witnesses, key=lambda w:w["id"])
