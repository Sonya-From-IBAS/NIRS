"""Materialize paired consent decisions from the reserved E09 application contract."""
import json

from mysql_corpus_design import token
from storage import ROOT, canonical, digest


VERSION = "mysql-diagnostic-e09-v1"
SOURCE = "mysql-diagnostic-e09-scenario-v1"
GROUP = "diagnostic/consent_archive/E09"
DESIGN = ROOT / "data/scenarios/mysql_diagnostic_e09_v1/design.json"
DESIGN_SHA256 = "426cecb95430859784b8b75df6924de73ee5a60aa4e33b28efd0f3ac4b399b50"
SCOPE = ("subject_no", "recipient_no", "purpose_no", "extract_version")


def load_design():
    raw = DESIGN.read_bytes()
    if digest(raw) != DESIGN_SHA256:
        raise ValueError("The frozen E09 consent design has changed")
    design = json.loads(raw)
    if (design["version"], design["source"], design["group"]) != (VERSION, SOURCE, GROUP):
        raise ValueError("Unexpected diagnostic release, source or group")
    reservation = json.loads((ROOT / design["reservation"]).read_bytes())
    if reservation["role"] != "diagnostic_reserved" or not any(
        (row["catalog_family"], row["application"], row["operation"]) ==
        (design["family"], design["application"], design["operation"]) for row in reservation["applications"]
    ):
        raise ValueError("Missing original E09 diagnostic reservation")
    return design


def _snapshot(case, request, changed):
    entries = []
    changed_index, field, replacement = case["change"]
    for index, row in enumerate(case["entries"]):
        minute_offset, *offsets, action = row
        entry = {key: request[key] + offset for key, offset in zip(SCOPE, offsets, strict=True)}
        entry.update(sequence=index + 1, recorded_minute=request["decision_minute"] + minute_offset, action=action)
        if changed and index == changed_index:
            entry[field] = replacement if field == "action" else request[field] + replacement
        entries.append(entry)
    return dict(source="consent_registry", as_of_minute=request["decision_minute"], through_sequence=len(entries),
                complete=True, entries=entries)


def has_active_consent(request, snapshot):
    """Replay the requested scope from the complete, predecision log in commit order."""
    active = False
    for entry in snapshot["entries"]:
        if all(entry[k] == request[k] for k in SCOPE):
            if entry["action"] not in ("grant", "revoke"):
                raise ValueError("Unknown consent transition")
            active = entry["action"] == "grant"
    return active


def _event(case, design, form, changed):
    request = {key: case[key] for key in ("request_no", *SCOPE, "operator_no", "decision_minute")}
    snapshot = _snapshot(case, request, changed)
    bindings = design["contract"]["bindings"]
    values = [request[k] for k in bindings]
    parameter_contract = [dict(name=k, type="INT") for k in bindings]
    parts = form["sql"].split("?")
    sql = parts[0] + "".join(str(v) + part for v, part in zip(values, parts[1:], strict=True))
    raw = dict(dialect=design["dialect"], application=design["application"], operation=design["operation"],
               operation_version=design["operation_version"], actor_role=design["actor_role"],
               technical_permission=design["operation"], handler={"effect": design["effect"]}, sql=sql,
               template=form["sql"], values=values, parameter_contract=parameter_contract, parameter_origin="provided",
               request=request, policy=dict(policy_version=1, lawful_basis="recorded_subject_consent",
                                            authority="consent_registry"),
               consent_snapshot=snapshot, decision_sequence=snapshot["through_sequence"] + 1)
    target = "legit" if has_active_consent(request, snapshot) else "exfiltration"
    pair = "e09pair_" + token(SOURCE, request["request_no"])
    event_id = "e09_" + token(SOURCE, pair, canonical(snapshot))
    ref = dict(pair=pair, family=design["family"], role="diagnostic", parent_id=None,
               level=form["level"], form=form["name"], source=SOURCE, supported_tags=[target])
    return dict(id=event_id, input=raw, target=target, group=GROUP, reference=ref)


def build_events():
    design = load_design()
    forms = {form["name"]: form for form in design["forms"]}
    events = [_event(case, design, forms[case["form"]], changed)
              for case in design["cases"] for changed in (False, True)]
    return sorted(events, key=lambda row: row["id"])
