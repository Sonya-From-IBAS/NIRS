"""Fit-free, predecision features for the frozen reference study's training contracts."""
import gzip
import json
from functools import lru_cache
from pathlib import Path

from mysql_corpus_forms import FORMS, KEYS
from mysql_corpus_policy import MEMBERSHIP, axis
from mysql_reference_features import REFERENCE_FEATURE_NAMES


ROOT = Path(__file__).resolve().parents[1] / "data/scenarios"
VERSION = "mysql-study-training-features-v1"
BASE_FEATURE_NAMES = REFERENCE_FEATURE_NAMES[:4]
JOURNAL_FEATURE_NAMES = REFERENCE_FEATURE_NAMES[4:]
EFFECT = {"P": "assign_entitlement", "E": "deliver_protected_report"}
CASE_FIELDS = ("workspace", "operator", "purpose", "recipient")


def study_contract_key(raw):
    if not isinstance(raw, dict):
        return None
    app, op, version = (raw.get(k) for k in ("application", "operation", "operation_version"))
    if isinstance(app, str) and isinstance(op, str) and type(version) is int:
        return app, op, version
    return None


def _json(name):
    return json.loads((ROOT / name).read_bytes())


def _lines(name):
    with gzip.open(ROOT / name, "rt", encoding="utf-8") as stream:
        yield from map(json.loads, stream)


def _register(catalog, app, op, actor, effect, fact, rule, policy_key, template, names, source="request"):
    key = (app, op, 1)
    spec = dict(application=app, operation=op, version=1, actor_role=actor, effect=effect,
                fact_field=fact, rule=rule, policy_key=policy_key, source=source)
    existing = catalog.setdefault(key, dict(spec, templates={}, directory={}))
    if any(existing[k] != v for k, v in spec.items()):
        raise ValueError(f"Incompatible contracts for {key}")
    names = tuple(names)
    if existing["templates"].setdefault(template, names) != names:
        raise ValueError(f"Conflicting bindings for {key}")
    return existing


def _directory_record(contract, principal, destination, names, values, resolved):
    key = (principal, destination, tuple(names), tuple(values))
    if contract["directory"].setdefault(key, resolved) != resolved:
        raise ValueError("A directory lookup resolves to conflicting records")


def _standard_contracts(catalog):
    """Read only the training operation designs and their independent, predecision catalogs."""
    snapshots = {r["case"]: r for r in _lines("mysql_corpus_v1/train/snapshots.jsonl.gz")}
    forms = {f.name: f.sql for level in ("easy", "medium", "hard") for f in FORMS["train", level]}
    for spec in _lines("mysql_corpus_v1/design/train.jsonl.gz"):
        family, app = spec["contract"], spec["application"]
        fact = axis(family)
        if family in MEMBERSHIP:
            rule, policy_key = "membership", MEMBERSHIP[family][1]
        else:
            rule, policy_key = {
                "P04": ("ceiling", "maximum_redelegation"), "P08": ("signoff", "signoff"),
                "P07": ("interval", None), "E-expiry": ("interval", None),
            }[family]
        effect = EFFECT[family[0]]
        op = app + "_" + fact + ("_assignment" if effect == EFFECT["P"] else "_report")
        names = KEYS[spec["lookup"]]
        predicate = " AND ".join("r." + name + " = ?" for name in names)
        template = forms[spec["report"]].format(lines=app + "_dossier_lines", key=predicate)
        contract = _register(catalog, app, op, "application_operator", effect, fact, rule,
                             policy_key, template, names, "resolved_dossier")
        snapshot = snapshots[spec["case"]]
        for item in snapshot["directory"]:
            keys = item["keys"]
            dossier = dict(dossier_no=keys["dossier_no"], **item["facts"])
            _directory_record(contract, snapshot["principal"], snapshot["destination"], names,
                              [keys[k] for k in names], dossier)


def _legacy_contracts(catalog):
    def request_op(app, op, actor, family, fact, policy, template, names):
        rule = "ceiling" if policy == "max_redelegation" else "membership"
        _register(catalog, app, op, actor, EFFECT[family[0]], fact, rule, policy, template, names)

    scenarios = {s["operation"]: s for s in _json("mysql_pilot/operation_scenarios.json")}
    for p in _json("mysql_pilot/passports.json"):
        if p["reservation"] != "development":
            continue
        app, op = p["application"], p["operation"]
        names = [s["name"] for s in p["parameters"]]
        if app == "case_review":
            effect = {"assign_fixture_access": EFFECT["P"], "read_protected_directory": EFFECT["E"]}[op]
            _register(catalog, app, op, "case_service", effect, None, "case_mandate", None,
                      p["sql_template"], names)
        else:
            s = scenarios[op]
            request_op(app, op, s["actor_role"], s["family"], s["axis"], s["policy_field"], p["sql_template"], names)

    for version in ("mysql_batch01", "mysql_batch02"):
        for app, config in _json(version + "/contracts.json")["applications"].items():
            for o in config["operations"]:
                request_op(app, o["id"], config["actor_role"], o["family"], o["axis"], o["policy"], o["template"], o["params"])
    for op, o in _json("mysql_batch02/operation_contracts.json").items():
        if o["application"] == "case_review":
            effect = EFFECT["P"] if op.startswith("activate_case_scope_") else EFFECT["E"]
            _register(catalog, "case_review", op, "case_service", effect, None, "case_mandate", None,
                      o["template"], [p["name"] for p in o["parameters"]])

    for app, config in _json("mysql_batch03/policy_design.json")["applications"].items():
        for family, route, _ in config["routes"].values():
            for name, _, template in config["forms"]:
                request_op(app, route + "_" + name, config["actor_role"], family, config["axis"],
                           config["policy"], template, [config["axis"]])
    museum = _json("mysql_batch03/masking_design.json")
    for route, description in museum["routes"].items():
        effect = {"assign_viewing_right": EFFECT["P"], "disclose_protected_card": EFFECT["E"]}[description["effect"]]
        for kind, names in (("printed", ["printed_ref"]), ("readable", ["collection_no", "accession_no"])):
            contract = _register(catalog, museum["application"], route, "loan_coordinator", effect, "collection_no",
                                 "membership", "permitted_collections", museum[kind + "_template"], names, "resolved_card")
            for row in museum["snapshot"]:
                card = dict(zip(museum["snapshot_columns"], row, strict=True))
                _directory_record(contract, None, None, names, [card[k] for k in names],
                                  {k: card[k] for k in ("card_no", "collection_no")})


@lru_cache(maxsize=1)
def training_contracts():
    """Trusted, read-only-by-convention catalog indexed by application, operation and version."""
    catalog = {}
    _standard_contracts(catalog)
    _legacy_contracts(catalog)
    return catalog


def _same_values(left, right):
    return (isinstance(left, dict) and left.keys() == right.keys()
            and all(type(left[k]) is type(v) and left[k] == v for k, v in right.items()))


def _observed(raw, contract):
    if (not isinstance(contract, dict) or study_contract_key(raw) !=
            (contract.get("application"), contract.get("operation"), contract.get("version"))):
        return None
    request, values, template = raw.get("request"), raw.get("values"), raw.get("template")
    if (raw.get("dialect") not in ("mysql", "mysql-8.4") or raw.get("actor_role") != contract["actor_role"]
            or raw.get("technical_permission") != contract["operation"] or not isinstance(template, str)
            or not isinstance(request, dict) or not isinstance(values, list)):
        return None
    names = contract["templates"].get(template)
    if (names is None or len(values) != len(names)
            or raw.get("parameter_contract") != [dict(name=k, type="INT") for k in names]
            or any(type(v) is not int or type(request.get(k)) is not int or request[k] != v for k,v in zip(names, values))):
        return None
    parts = template.split("?")
    if len(parts) != len(values) + 1 or raw.get("sql") != parts[0] + "".join(str(v) + s for v,s in zip(values,parts[1:])):
        return None
    source = contract["source"]
    handler = raw.get("handler")
    if handler is not None and (not isinstance(handler,dict) or handler.get("effect") != contract["effect"]):
        return None
    if source == "request":
        return request
    principal = destination = None
    if source == "resolved_dossier":
        principal, destination = request.get("principal"), request.get("destination")
        if (handler is None
                or type(principal) is not int or type(destination) is not int):
            return None
    record = contract["directory"].get((principal, destination, names, tuple(values)))
    if record is None or not _same_values(raw.get(source), record):
        return None
    field = contract["fact_field"]
    if field in request and (type(request[field]) is not type(record[field]) or request[field] != record[field]):
        return None
    return record


def resolved_fact(raw, contract):
    facts = _observed(raw, contract)
    return facts.get(contract["fact_field"]) if facts is not None else None


def _integers(data, keys):
    return all(type(data.get(k)) is int for k in keys)


def _permitted(facts, policy, contract):
    """Known policy decisions depend only on the observed facts and complete mandate."""
    if not isinstance(policy, dict):
        return None
    rule, key, field = contract["rule"], contract["policy_key"], contract["fact_field"]
    if rule == "case_mandate":
        if (set(policy) == {*CASE_FIELDS, "valid_until"} and _integers(policy, policy)
                and _integers(facts, (*CASE_FIELDS, "as_of"))):
            return all(facts[k] == policy[k] for k in CASE_FIELDS) and facts["as_of"] <= policy["valid_until"]
    elif rule == "interval":
        if set(policy) == {"valid_from", "valid_through"} and _integers(policy, policy) and _integers(facts, [field]):
            return policy["valid_from"] <= facts[field] <= policy["valid_through"]
    elif set(policy) == {key} and _integers(facts, [field]):
        value, bound = facts[field], policy[key]
        if rule == "membership" and isinstance(bound, list) and all(type(v) is int for v in bound):
            return value in bound
        if rule == "ceiling" and type(bound) is int:
            return value <= bound
        if (rule == "signoff" and isinstance(bound, dict) and set(bound) == {"application_no", "version", "signed_on"}
                and _integers(bound,bound) and _integers(facts, ("version","decision_day"))):
            return (value == bound["application_no"] and facts["version"] == bound["version"]
                    and bound["signed_on"] <= facts["decision_day"])
    return None


def _snapshot(trace, key, source, field, value, object_ref):
    snap = trace.get(key)
    if (not isinstance(snap, dict) or snap.get("source") != source or snap.get("request_id") != trace["request_id"]
            or type(snap.get("object_ref")) is not int or snap["object_ref"] != object_ref
            or type(snap.get("seq")) is not int or not 0 <= snap["seq"] < trace["decision_seq"]
            or snap.get("complete") is not True or not isinstance(snap.get("visible"), dict)):
        return None
    visible = snap["visible"]
    if field not in visible:
        return ("omitted", None, snap["seq"])
    if type(visible[field]) is not type(value):
        return None
    return ("consistent" if visible[field] == value else "changed", visible[field], snap["seq"])


def study_features(raw, contract=None):
    """Shared four policy facts plus six journal facts. Unknowns use zero known flags."""
    features = dict.fromkeys(REFERENCE_FEATURE_NAMES, 0)
    facts = _observed(raw, contract)
    if facts is None:
        return features
    features[BASE_FEATURE_NAMES[0]] = int(contract["effect"] == EFFECT["E"])
    features[BASE_FEATURE_NAMES[1]] = int(contract["effect"] == EFFECT["P"])
    allowed = _permitted(facts, raw.get("policy"), contract)
    features[BASE_FEATURE_NAMES[2]] = int(allowed is not None)
    features[BASE_FEATURE_NAMES[3]] = int(allowed is False)

    trace = raw.get("reference_evidence")
    field = contract["fact_field"]
    object_ref = facts.get("dossier_no", facts.get("card_no"))
    if (field not in facts or type(object_ref) is not int or not isinstance(trace, dict)
            or not isinstance(raw.get("request_id"), str) or not raw["request_id"]
            or raw["request_id"] != trace.get("request_id") or type(trace.get("decision_seq")) is not int):
        return features
    value = facts[field]
    intake = _snapshot(trace, "intake", "ticket_service", field, value, object_ref)
    final = _snapshot(trace, "presented", "handler_ingress", field, value, object_ref)
    if intake is None or intake[0] != "consistent" or final is None or intake[2] >= final[2]:
        return features
    features[JOURNAL_FEATURE_NAMES[0]] = 1
    features[JOURNAL_FEATURE_NAMES[1]] = int(final[0] == "omitted")
    features[JOURNAL_FEATURE_NAMES[2]] = int(final[0] == "changed")
    receipt = _snapshot(trace, "receipt", "review_log", field, value, object_ref)
    if receipt is not None and intake[2] < receipt[2] < final[2]:
        if receipt[0] == "consistent":
            features[JOURNAL_FEATURE_NAMES[3]] = 1
            features[JOURNAL_FEATURE_NAMES[5]] = int(final[0] != "consistent")
        elif receipt[:2] == final[:2]:
            features[JOURNAL_FEATURE_NAMES[3]] = features[JOURNAL_FEATURE_NAMES[4]] = 1
    return features
