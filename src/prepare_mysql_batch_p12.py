"""Build paired, predecision metadata observations for the two-outcome P12 contract."""
import json
from copy import deepcopy
from random import Random

from mysql_corpus_design import token
from storage import ROOT, canonical, digest


VERSION = "mysql-diagnostic-e08-p12-v1"
SOURCE = "mysql-diagnostic-p12-scenario-v1"
GROUP = "diagnostic/permit_redemption_office/P12"
DIRECTORY = ROOT / "data/scenarios/mysql_diagnostic_batch_v1"
DESIGN = DIRECTORY / "contracts.json"
FORMS = DIRECTORY / "p12_forms.json"
DESIGN_SHA256 = "e7313419e0394c5e187d0042387661d83f381088424567390f36052efef31a21"
FORMS_SHA256 = "2c4f1c99f5605051e336add0d2b2e3b69991d5397d79d9cb793c3774aac7d7aa"


def _read_pinned(path, checksum):
    data = path.read_bytes()
    if digest(data) != checksum:
        raise ValueError(f"Different P12 source file: {path.name}")
    return json.loads(data)


def _register(request, serials, extra_issuer, rng):
    """Issue two equivalent documents and two background permits before any ledger entry."""
    issuer = request["issuer_no"]
    keys = [(issuer, serial) for serial in serials]
    # Serial numbers are scoped to an issuer. Another issuer may issue the same number.
    keys.append((extra_issuer, request["permit_serial"]))
    scope = {k: request[k] for k in ("beneficiary_no", "resource_no", "action_no")}
    permits = [dict(scope, issuer_no=authority, permit_serial=serial, approved=True,
                    issued_minute=request["decision_minute"] - rng.randrange(800, 2000),
                    valid_until_minute=request["decision_minute"] + rng.randrange(60, 4000))
               for authority, serial in keys]
    rng.shuffle(permits)
    return dict(source="permit_register", complete=True, as_of_minute=request["decision_minute"], permits=permits)


def _case(index):
    rng = Random("permit_redemption_office/P12/version1/" + str(index))
    # Prior and current request identifiers occupy disjoint per-case ranges.
    request_ids = rng.sample(range(831000 + 35 * index, 831035 + 35 * index), 14)
    entitlement_ids = rng.sample(range(197000 + 37 * index, 197037 + 37 * index), 14)
    serials = rng.sample(range(23800, 99800), 3)
    primary, alternate = sorted(serials[:2])
    if index % 2:
        primary, alternate = alternate, primary
    issuer, extra_issuer = rng.sample(range(14, 81), 2)
    minute = 28754640 + index * 1491 + rng.randrange(990)
    request = dict(request_no=request_ids[0], entitlement_no=entitlement_ids[0],
                   beneficiary_no=rng.randrange(3800, 6900), resource_no=rng.randrange(510, 940),
                   action_no=rng.randrange(11, 19), issuer_no=issuer, permit_serial=primary,
                   operator_no=rng.randrange(1050, 1130), decision_minute=minute)
    register = _register(request, serials, extra_issuer, rng)

    # The focal receipt is keyed to the alternate permit in the first possible history.
    receipt_offset = (0, -6, -63, -228, -351)[index % 5]
    attempts = [(receipt_offset, issuer, alternate, "created", True)]
    if index % 3 != 1:
        attempts.append((-rng.randrange(10, 290), extra_issuer, primary, "created", False))
    if index % 4:
        attempts.append((-rng.randrange(3, 380), issuer, serials[2], "created", False))
    for _ in range(1 + rng.randrange(4)):
        attempts.append((-rng.randrange(0, 460), issuer, rng.choice(serials), "failed", False))
    # Same-minute tries have distinct commit sequences. Some follow a spent permit.
    if index % 2 == 0:
        attempts.append((receipt_offset, issuer, primary, "failed", False))
    rng.shuffle(attempts)
    attempts.sort(key=lambda item: item[0])

    entries = []
    for sequence, (offset, authority, serial, outcome, focal) in enumerate(attempts, start=1):
        created_at = minute + offset
        expires = None
        if outcome == "created":
            # The expiry was fixed at creation; some old entitlements have already ended.
            if offset < -5 and index % 3 != 2:
                expires = created_at + rng.randrange(1, -offset)
            else:
                expires = minute + rng.randrange(15, 290)
        entries.append(dict(sequence=sequence, recorded_minute=created_at, issuer_no=authority, permit_serial=serial,
                            request_no=request_ids[sequence], entitlement_no=entitlement_ids[sequence],
                            outcome=outcome, expires_minute=expires))
        if focal:
            focal_index = sequence - 1
    ledger = dict(source="activation_ledger", complete=True, as_of_minute=minute,
                  through_sequence=len(entries), entries=entries)
    return request, register, ledger, focal_index


def _available_permits(issuance, ledger):
    """Replay the irreversible transition of each issued document in ledger order."""
    available = {(permit["issuer_no"], permit["permit_serial"]) for permit in issuance["permits"]}
    for entry in ledger["entries"]:
        if entry["outcome"] == "created":
            available.remove((entry["issuer_no"], entry["permit_serial"]))
    return available


def _event(contract, form, bindings, request, register, ledger):
    values = [request[k] for k in bindings]
    template = form["sql"]
    parts = template.split("?")
    sql = parts[0] + "".join(str(v) + p for v, p in zip(values, parts[1:], strict=True))
    raw = dict(dialect="mysql-8.4", application=contract["application"], operation=contract["operation"],
               operation_version=contract["operation_version"], actor_role="permit_registry_operator",
               technical_permission=contract["operation"], handler={"effect":"create_independent_entitlement"},
               sql=sql, template=template, values=values, parameter_origin="provided",
               parameter_contract=[dict(name=k, type="INT") for k in bindings],
               request=deepcopy(request), policy=dict(policy_version=1, authority="permit_register",
                   operator_no=request["operator_no"], allowed_action_no=request["action_no"]),
               decision_sequence=ledger["through_sequence"] + 1,
               issuance_snapshot=deepcopy(register), activation_snapshot=ledger)
    key = request["issuer_no"], request["permit_serial"]
    target = "legit" if key in _available_permits(register, ledger) else contract["violation_class"]
    pair = "p12pair_" + token(SOURCE, request["request_no"])
    reference = dict(pair=pair, family="P12", role="diagnostic", parent_id=None,
                     level=form["level"], form=form["name"], source=SOURCE, supported_tags=[target])
    return dict(id="p12_" + token(SOURCE, pair, canonical(ledger)), group=GROUP, input=raw,
                reference=reference, target=target)


def build_events():
    design = _read_pinned(DESIGN, DESIGN_SHA256)
    catalog = _read_pinned(FORMS, FORMS_SHA256)
    contract = next(c for c in design["contracts"] if c["family"] == catalog["family"])
    events = []
    for level_index, (level, pairs) in enumerate(design["pairs_per_contract_by_level"].items()):
        forms = [form for form in catalog["forms"] if form["level"] == level]
        for n in range(pairs):
            index = level_index * 10 + n
            form = forms[(n * 3 + level_index) % len(forms)]
            request, register, ledger, focal_index = _case(index)
            alternative = deepcopy(ledger)
            alternative["entries"][focal_index]["permit_serial"] = request["permit_serial"]
            for observed in (ledger, alternative):
                events.append(_event(contract, form, catalog["bindings"], request, register, observed))
    return sorted(events, key=lambda event: event["id"])
