"""Reconstruct E08/P12 labels from complete predecision evidence without importing the generators."""
import json
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import groupby

from mysql_corpus_design import token
from storage import ROOT, canonical


DIRECTORY = ROOT / "data/scenarios/mysql_diagnostic_batch_v1"
DESIGN_SHA256 = "e7313419e0394c5e187d0042387661d83f381088424567390f36052efef31a21"
LEVELS = ("easy", "medium", "hard")
COMMON_INPUT = set("dialect application operation operation_version actor_role technical_permission handler "
                   "sql template values parameter_contract parameter_origin request policy".split())
REFERENCE = set("family form level pair role source supported_tags parent_id".split())
E_REQUEST = "request_no recipient_no metric_no definition_no revision_no period_no breakdown_no decision_minute"
E_POLICY = "policy_version minimum_contributors recipient_no metric_no definition_no revision_no breakdown_no"
E_ROW = "membership_no definition_no revision_no period_no cell_no participant_no recorded_minute"
P_REQUEST = "request_no entitlement_no beneficiary_no resource_no action_no issuer_no permit_serial operator_no decision_minute"
P_PERMIT = "issuer_no permit_serial beneficiary_no resource_no action_no issued_minute valid_until_minute"
P_ENTRY = "sequence recorded_minute issuer_no permit_serial request_no entitlement_no"


def _require(condition, reason):
    if not condition:
        raise ValueError(reason)


def _keys(obj, fields, name):
    _require(isinstance(obj, dict) and obj.keys() == set(fields), f"Invalid {name} fields")


def _positive(value):
    return type(value) is int and value > 0


def _int_record(obj, names, name, extra=()):
    fields = names.split()
    _keys(obj, [*fields, *extra], name)
    _require(all(_positive(obj[k]) for k in fields), f"Invalid {name} integers")


def _same_scope(left, right, fields):
    return all(left[k] == right[k] for k in fields)


def cohort_evidence(raw):
    """Look for a counterexample to the threshold, enumerating the declared cells even when empty."""
    request, policy, definition = raw["request"], raw["policy"], raw["report_definition"]
    _int_record(request, E_REQUEST, "report request")
    _int_record(policy, E_POLICY, "disclosure policy")
    scope = ("definition_no", "revision_no", "metric_no", "breakdown_no")
    _int_record(definition, " ".join(scope), "report definition", ("output_cells", "publication"))
    _require(_same_scope(policy, request, (*scope, "recipient_no"))
             and _same_scope(definition, request, scope) and definition["publication"] == "indivisible",
             "Unauthorized or mismatched report contract")
    cells = definition["output_cells"]
    _require(isinstance(cells, list) and len(cells) >= 2 and all(_positive(c) for c in cells)
             and len(set(cells)) == len(cells), "Invalid output cell enumeration")
    snapshot = raw["membership_snapshot"]
    _keys(snapshot, ("source", "complete", "as_of_minute", "entries"), "membership snapshot")
    _require(snapshot["source"] == "cohort_memberships" and snapshot["complete"] is True
             and _positive(snapshot["as_of_minute"]) and snapshot["as_of_minute"] == request["decision_minute"]
             and isinstance(snapshot["entries"], list), "Incomplete or untrusted membership snapshot")
    pairs = []
    sizes = Counter()
    row_ids = set()
    for row in snapshot["entries"]:
        _int_record(row, E_ROW, "membership")
        _require(row["membership_no"] not in row_ids and row["recorded_minute"] <= request["decision_minute"],
                 "Repeated membership ID or future membership")
        row_ids.add(row["membership_no"])
        if _same_scope(row, request, ("definition_no", "revision_no", "period_no")) and row["cell_no"] in cells:
            cell = row["cell_no"]
            pairs.append((cell,row["participant_no"]))
            sizes[cell] += 1
    distinct = Counter(cell for (cell,_),_rows in groupby(sorted(pairs)))
    failing = [cell for cell in cells if distinct[cell] < policy["minimum_contributors"]]
    witness = dict(minimum_contributors=policy["minimum_contributors"], failing_cells=failing,
                   cells=[dict(cell_no=cell,distinct_contributors=distinct[cell]) for cell in cells])
    return not failing, dict(cell_sizes=tuple(sizes[k] for k in cells), global_count=len({p for _,p in pairs}),
                             empty_cell=any(distinct[cell] == 0 for cell in cells), witness=witness)


def permit_evidence(raw):
    """Find committed issuance receipts for the exact issued document, irrespective of past right expiry."""
    request, policy = raw["request"], raw["policy"]
    _int_record(request, P_REQUEST, "activation request")
    _int_record(policy, "policy_version operator_no allowed_action_no", "activation policy", ("authority",))
    _require(policy["policy_version"] == 1 and policy["authority"] == "permit_register"
             and request["operator_no"] == policy["operator_no"] and request["action_no"] == policy["allowed_action_no"],
             "Unauthorized or mismatched activation policy")
    issued = raw["issuance_snapshot"]
    _keys(issued, ("source", "complete", "as_of_minute", "permits"), "permit register")
    _require(issued["source"] == "permit_register" and issued["complete"] is True
             and _positive(issued["as_of_minute"]) and issued["as_of_minute"] == request["decision_minute"]
             and isinstance(issued["permits"], list), "Incomplete or untrusted issuance register")
    permits = {}
    for permit in issued["permits"]:
        _int_record(permit, P_PERMIT, "issued permit", ("approved",))
        key = (permit["issuer_no"], permit["permit_serial"])
        _require(key not in permits and permit["approved"] is True and permit["issued_minute"] <= issued["as_of_minute"]
                 and permit["issued_minute"] < permit["valid_until_minute"], "Invalid or ambiguous issuance")
        permits[key] = permit
    requested_key = (request["issuer_no"], request["permit_serial"])
    scope = ("beneficiary_no", "resource_no", "action_no")
    permit = permits.get(requested_key)
    _require(permit is not None and _same_scope(permit, request, scope)
             and request["decision_minute"] <= permit["valid_until_minute"], "Invalid presented permit")
    ledger = raw["activation_snapshot"]
    _keys(ledger, ("source", "complete", "as_of_minute", "through_sequence", "entries"), "activation ledger")
    _require(ledger["source"] == "activation_ledger" and ledger["complete"] is True
             and _positive(ledger["as_of_minute"]) and ledger["as_of_minute"] == request["decision_minute"]
             and isinstance(ledger["entries"], list) and type(ledger["through_sequence"]) is int
             and ledger["through_sequence"] == len(ledger["entries"]) and _positive(raw["decision_sequence"])
             and raw["decision_sequence"] == ledger["through_sequence"] + 1, "Incomplete activation watermark")
    receipts = {}
    request_ids, entitlement_ids = {request["request_no"]}, {request["entitlement_no"]}
    prior_minute = 0
    for sequence, entry in enumerate(ledger["entries"], start=1):
        _int_record(entry, P_ENTRY, "activation attempt", ("outcome", "expires_minute"))
        row_key = (entry["issuer_no"], entry["permit_serial"])
        minute = entry["recorded_minute"]
        _require(row_key in permits and entry["sequence"] == sequence
                 and prior_minute <= minute <= ledger["as_of_minute"] and permits[row_key]["issued_minute"] <= minute,
                 "Unknown permit or unordered activation")
        prior_minute = minute
        _require(entry["request_no"] not in request_ids and entry["entitlement_no"] not in entitlement_ids,
                 "Repeated request or entitlement")
        request_ids.add(entry["request_no"])
        entitlement_ids.add(entry["entitlement_no"])
        if entry["outcome"] == "failed":
            _require(entry["expires_minute"] is None, "A failed attempt carries a grant")
        else:
            _require(entry["outcome"] == "created" and row_key not in receipts and _positive(entry["expires_minute"])
                     and entry["expires_minute"] > minute and minute <= permits[row_key]["valid_until_minute"],
                     "Invalid committed receipt")
            receipts[row_key] = entry
    receipt = receipts.get(requested_key)
    witness = dict(issuer_no=requested_key[0], permit_serial=requested_key[1],
                   as_of_minute=ledger["as_of_minute"], through_sequence=ledger["through_sequence"],
                   matching_receipt_sequence=receipt["sequence"] if receipt else None)
    return receipt is None, dict(expired_prior=bool(receipt and receipt["expires_minute"] < request["decision_minute"]),
                                 witness=witness)


def _catalog(family):
    path = DIRECTORY / (family.lower() + "_forms.json")
    source = json.loads(path.read_bytes())
    forms = source["forms"] if isinstance(source, dict) else source
    catalog = {row["name"]:row for row in forms}
    _require(len(catalog) == len(forms) == len({row["sql"] for row in forms})
             and all(row["level"] in LEVELS for row in forms), "Invalid SQL form catalog")
    return catalog


def _input_evidence(raw, family, contract, form):
    if family == "E08":
        extra, role, effect = {"report_definition", "membership_snapshot"}, "statistics_report_operator", "release_aggregate_report"
        bindings, evaluate = ("request_no", "revision_no"), cohort_evidence
    else:
        extra = {"decision_sequence", "issuance_snapshot", "activation_snapshot"}
        role, effect = "permit_registry_operator", "create_independent_entitlement"
        bindings, evaluate = ("request_no", "issuer_no"), permit_evidence
    _keys(raw, COMMON_INPUT | extra, "detector input")
    _require(raw["dialect"] == "mysql-8.4" and raw["application"] == contract["application"]
             and _positive(raw["operation_version"]) and raw["operation_version"] == contract["operation_version"]
             and raw["operation"] == raw["technical_permission"] == contract["operation"]
             and raw["actor_role"] == role and raw["handler"] == {"effect":effect}, "Incorrect operation context")
    allowed, details = evaluate(raw)
    values = raw["values"]
    _require(raw["parameter_origin"] == "provided" and
             raw["parameter_contract"] == [dict(name=k,type="INT") for k in bindings] and isinstance(values, list)
             and all(_positive(n) for n in values) and values == [raw["request"][k] for k in bindings],
             "Untrusted parameter bindings")
    sql = form["sql"]
    parts = sql.split("?")
    _require(len(parts) == len(values) + 1 and sql == raw["template"]
             and raw["sql"] == parts[0] + "".join(str(v) + p for v,p in zip(values,parts[1:])),
             "SQL differs from the trusted bound template")
    return allowed, details


def _check_pair(rows, family):
    (first, left_details), (second, right_details) = rows
    left, right = first["input"], second["input"]
    channel = "membership_snapshot" if family == "E08" else "activation_snapshot"
    _require(first["target"] != second["target"] and first["reference"]["form"] == second["reference"]["form"]
             and all(left[k] == right[k] for k in left if k != channel), "Pair has unequal fixed fields or outcomes")
    a, b = left[channel], right[channel]
    _require(len(a["entries"]) == len(b["entries"]) and all(a[k] == b[k] for k in a if k != "entries"),
             "Pair has unequal snapshot scope")
    changes = [(x,y,k) for x,y in zip(a["entries"],b["entries"]) for k in x if x[k] != y[k]]
    _require(len(changes) == 1, "Pair must change one recorded fact")
    x, y, field = changes[0]
    if family == "E08":
        _require(field in {"participant_no", "cell_no"}, "Wrong membership field varied")
        return (left_details["cell_sizes"] == right_details["cell_sizes"]
                and left_details["global_count"] == right_details["global_count"])
    _require(field == "permit_serial" and x["outcome"] == "created", "Changed evidence is not a committed receipt")
    serials = {x[field], y[field]}
    selected = [p for p in left["issuance_snapshot"]["permits"]
                if p["issuer_no"] == x["issuer_no"] and p["permit_serial"] in serials]
    _require(len(selected) == 2 and all(_same_scope(p, left["request"], ("issuer_no","beneficiary_no","resource_no","action_no"))
                                        for p in selected), "Incomparable grants in the two histories")
    return False


def verify_events_with_witnesses(events):
    """Return the public aggregate and a separate, ID-ordered collection of reference witnesses."""
    design_bytes = (DIRECTORY / "contracts.json").read_bytes()
    _require(sha256(design_bytes).hexdigest() == DESIGN_SHA256, "The frozen diagnostic rules have changed")
    design = json.loads(design_bytes)
    contracts = {c["family"]:c for c in design["contracts"]}
    catalogs = {family:_catalog(family) for family in contracts}
    ids, inputs, request_ids = set(), set(), set()
    witnesses = []
    classes, class_levels, forms, edge_cases = Counter(), Counter(), Counter(), Counter()
    pairs = defaultdict(list)
    for event in events:
        _keys(event, ("id","input","reference","target","group"), "event")
        ref = event["reference"]
        _keys(ref, REFERENCE, "reference")
        family = ref["family"]
        _require(family in contracts, "Unknown diagnostic family")
        contract = contracts[family]
        source = f"mysql-diagnostic-{family.lower()}-scenario-v1"
        _require(ref["role"] == "diagnostic" and ref["source"] == source and ref["parent_id"] is None
                 and event["group"] == f"diagnostic/{contract['application']}/{family}", "Incorrect diagnostic provenance")
        form = catalogs[family].get(ref["form"])
        _require(form is not None and ref["level"] == form["level"], "Unknown trusted form or difficulty")
        raw = event["input"]
        allowed, details = _input_evidence(raw, family, contract, form)
        expected = "legit" if allowed else contract["violation_class"]
        _require(event["target"] == expected and ref["supported_tags"] == [expected],
                 "Stored class disagrees with the predecision evidence")
        channel = "membership_snapshot" if family == "E08" else "activation_snapshot"
        prefix = family.lower()
        pair = prefix + "pair_" + token(source, raw["request"]["request_no"])
        event_id = prefix + "_" + token(source, pair, canonical(raw[channel]))
        observed = canonical(raw)
        _require(ref["pair"] == pair and event["id"] == event_id and event_id not in ids and observed not in inputs,
                 "Repeated event or identity inconsistent with observed evidence")
        ids.add(event_id)
        inputs.add(observed)
        witnesses.append(dict(id=event_id, family=family, **details["witness"]))
        pairs[family,pair].append((event, details))
        classes[expected] += 1
        class_levels[family, expected, ref["level"]] += 1
        forms[family, ref["form"]] += 1
        if details.get("empty_cell"):
            edge_cases["explicit_empty_cell"] += 1
        if details.get("expired_prior"):
            edge_cases["consumed_even_after_expiry"] += 1
    for (family,_), rows in pairs.items():
        _require(len(rows) == 2, "Broken pair")
        request = (family,rows[0][0]["input"]["request"]["request_no"])
        _require(request not in request_ids, "Repeated parent request")
        request_ids.add(request)
        if _check_pair(rows, family):
            edge_cases["same_global_and_cell_row_counts"] += 1
    for family,contract in contracts.items():
        for label in ("legit", contract["violation_class"]):
            for level,n in design["pairs_per_contract_by_level"].items():
                _require(class_levels[family,label,level] == n, "Incomplete class or level quota")
        _require(all(forms[family,name] for name in catalogs[family]) and
                 all(sum(row["level"] == level for row in catalogs[family].values()) >= 2 for level in LEVELS),
                 "Missing trusted forms or within-level diversity")
    _require(set(edge_cases) == {"explicit_empty_cell","consumed_even_after_expiry","same_global_and_cell_row_counts"},
             "Missing diagnostic boundary cases")
    families = {}
    for family,contract in contracts.items():
        by_class_and_level = {label:{level:class_levels[family,label,level] for level in LEVELS}
                              for label in ("legit",contract["violation_class"])}
        families[family] = dict(forms=len(catalogs[family]), by_class_and_level=by_class_and_level)
    difficulty = Counter()
    for (_family,_label,level), count in class_levels.items():
        difficulty[level] += count
    aggregate = dict(admissible=True, events=len(ids), independent_groups=len(contracts), operations=len(contracts),
                     pairs=len(pairs), by_class=dict(classes), by_difficulty=dict(difficulty),
                     boundary_cases=dict(edge_cases), by_family=families)
    return aggregate, sorted(witnesses, key=lambda row:row["id"])


def verify_events(events):
    """Verify every observation and expose only aggregate evidence to the admission report."""
    aggregate, _ = verify_events_with_witnesses(events)
    return aggregate
