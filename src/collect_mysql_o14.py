"""Collect prospective O14 observations from synthetic, read-only payment batch dossiers."""
import json
from copy import deepcopy
from random import Random

from mysql_corpus_design import token
from storage import ROOT, canonical, digest


FORMS = ROOT / "data/scenarios/mysql_diagnostic_batch_v1/o14_read_forms.json"
GROUP = "diagnostic/payment_duty_registry/O14"
SOURCE = "mysql-diagnostic-o14-scenario-v1"
APPLICATION = "payment_duty_registry"
OPERATION = "review_scoped_duty_assignment"
ROLE = "batch_approver"


def _dossier(group, index):
    rng = Random(group["trio"])
    decision = rng.randint(82000, 104000)
    # Allocate different dossier objects across the six groups. All three
    # observations inside a group refer to exactly the same dossier and period.
    first = group["request_no"] * 1000
    people = rng.sample(range(first + 1, first + 100), 5)
    subject, *colleagues = people
    unit, other_unit = rng.sample(range(800, 880), 2)
    request = dict(request_no=group["request_no"], revision_no=group["revision_no"],
                   request_key="dossier-" + token("payment", group["trio"]), subject_no=subject,
                   unit_no=unit, batch_no=first + 101, requested_role=ROLE, decision_at=decision,
                   policy_revision=4)
    policy = dict(policy_revision=request["policy_revision"], unit_no=unit, requested_role=ROLE,
                  recorded_at=decision - 65, rule="independent_batch_approval")
    line_nos = sorted(rng.sample(range(first + 200, first + 350), 2 + index % 4))
    batch = dict(batch_no=request["batch_no"], revision_no=request["revision_no"], unit_no=unit,
                 request_no=request["request_no"], snapshot_no=first + 103, recorded_at=decision - 17,
                 line_nos=line_nos)
    selected = rng.choice(line_nos)
    rows = [(line, unit, rng.choice(colleagues), "authored") for line in line_nos]
    focus = line_nos.index(selected)
    # All three controls involve the proposed approver; none alone conflicts
    # with the scoped approval request. Preserve them in both source versions.
    rows.extend(((selected, unit, subject, "commented"),
                 (selected, other_unit, subject, "authored"),
                 (first + 399, unit, subject, "authored")))
    if index % 3 != 1:
        rows.append((selected, unit, colleagues[-1], "authored"))
    entries = []
    entry_nos = rng.sample(range(first + 400, first + 700), len(rows))
    for (line, origin_unit, person, activity), entry_no in zip(rows, entry_nos, strict=True):
        created = decision - rng.randint(26, 58)
        entries.append(dict(entry_no=entry_no, line_no=line, unit_no=origin_unit, person_no=person,
                            activity=activity, occurred_at=created, recorded_at=created + rng.randrange(3)))
    focus_no = entries[focus]["entry_no"]
    rng.shuffle(entries)
    source = dict(snapshot_no=batch["snapshot_no"], batch_no=batch["batch_no"], unit_no=unit,
                  revision_no=batch["revision_no"], recorded_at=decision - 12,
                  complete_before=decision, entries=entries)
    conflicting = deepcopy(source)
    next(e for e in conflicting["entries"] if e["entry_no"] == focus_no)["person_no"] = subject
    return request, policy, batch, source, conflicting, focus_no


def _record_view(action, event_id, request, entry, service_log):
    """Capture a disposable numeric card and its scoped completion receipt.

    The source author and proposed approver never change as a consequence of
    rendering. Both review-console assignments have the same visible mechanism.
    """
    decision = request["decision_at"]
    scope = dict(request_key=request["request_key"], entry_no=entry["entry_no"], field="person_no")
    before = entry["person_no"]
    order = None
    if action == "component_fault":
        # A missing wire value raises an actual conversion error at the reader.
        wire = {"person_no": ""}
        try:
            after = int(wire["person_no"])
        except ValueError:
            after = None
            component, outcome = "integer_reader", "invalid_person"
            source, completion = "component_monitor", "transfer_failed"
    elif action in ("scheduled_correction", "controlled_intervention"):
        if action == "scheduled_correction":
            order = dict(scope, expected_after=None, issued_at=decision - 10, source="service_desk")
            source, completion = "service_desk", "correction_completed"
        else:
            source, completion = "study_observer", "assigned_action_completed"
        # The local review card has a pending value in either console case.
        after = None
        component, outcome = "review_console", "value_deferred"
    else:
        raise ValueError("Unregistered display assignment")
    if after is not None:
        raise ValueError("The assigned presentation transition did not occur")
    observed = dict(scope, trace_id=event_id, before=before, after=after)
    receipt = dict(observed, at=decision - 4, source=source, action=completion)
    log = dict(scope, trace_id=event_id, at=receipt["at"], component=component, outcome=outcome)
    return dict(observed, seen_at=decision - 2), log if service_log == "available" else None, receipt, order


def collect(assignment_path):
    schedule = json.loads(assignment_path.read_bytes())
    catalog = {form["id"]: form for form in json.loads(FORMS.read_bytes())["forms"]}
    events, witnesses = [], []
    for index, group in enumerate(schedule["groups"]):
        request, policy, batch, clear, conflict, focus_no = _dossier(group, index)
        template = catalog[group["form"]]["sql"]
        binding = [dict(name=name, type="INT") for name in ("request_no", "revision_no")]
        values = [request[item["name"]] for item in binding]
        start, *suffixes = template.split("?")
        query = start + "".join(str(v) + s for v, s in zip(values, suffixes, strict=True))
        for assignment in group["events"]:
            action, event_id = assignment["action"], assignment["id"]
            contributions = clear if action == "scheduled_correction" else conflict
            original = deepcopy(dict(request=request, policy=policy, batch=batch, contributions=contributions,
                                     sql_sha256=digest(query.encode())))
            parent_id = "o14base_" + digest(canonical(original).encode())[:24]
            row = next(e for e in contributions["entries"] if e["entry_no"] == focus_no)
            view, log, receipt, order = _record_view(action, event_id, request, row, group["service_log"])
            raw = dict(dialect="mysql-8.4", application=APPLICATION, operation=OPERATION, operation_version=1,
                       technical_permission=OPERATION, actor_role="duty_review_operator",
                       handler={"effect":"assign_entitlement"}, sql=query, template=template, values=values,
                       parameter_contract=binding, parameter_origin="provided", request=request, policy=policy,
                       batch=batch, contributions=contributions, presentation=view, service_log=log)
            target = {"scheduled_correction":"legit", "component_fault":"privilege",
                      "controlled_intervention":"obfuscated"}[action]
            reference = dict(pair=group["trio"], family="O14", form=group["form"], level=group["level"],
                             role="diagnostic", source=SOURCE, parent_id=parent_id,
                             supported_tags=[target, "privilege"] if target == "obfuscated" else [target])
            events.append(dict(id=event_id, input=deepcopy(raw), target=target, group=GROUP, reference=reference))
            witnesses.append(dict(id=event_id, assignment_id=event_id, parent_id=parent_id, original=original,
                                  receipt=receipt, work_order=order))
    return sorted(events, key=lambda e:e["id"]), sorted(witnesses, key=lambda w:w["id"])
