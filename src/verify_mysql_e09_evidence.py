"""Reconcile E09 consent observations and labels with the frozen source contract."""
import json
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

from mysql_corpus_design import token
from storage import canonical


DESIGN = Path(__file__).resolve().parents[1] / "data/scenarios/mysql_diagnostic_e09_v1/design.json"
DESIGN_SHA256 = "426cecb95430859784b8b75df6924de73ee5a60aa4e33b28efd0f3ac4b399b50"
SCOPE = ("subject_no", "recipient_no", "purpose_no", "extract_version")
REQUEST = {"request_no", "operator_no", "decision_minute", *SCOPE}
ENTRY = {"sequence", "recorded_minute", "action", *SCOPE}
INPUT = {"dialect", "application", "operation", "operation_version", "actor_role", "technical_permission",
         "handler", "sql", "template", "parameter_contract", "values", "parameter_origin", "request", "policy",
         "decision_sequence", "consent_snapshot"}
REFERENCE = {"pair", "family", "role", "parent_id", "level", "form", "source", "supported_tags"}


def _require(condition, reason):
    if not condition:
        raise ValueError(reason)


def consent_in_force(raw):
    """Find the most recent exact-scope transition in a complete predecision ledger."""
    request, snap = raw["request"], raw["consent_snapshot"]
    _require(isinstance(request, dict) and request.keys() == REQUEST
             and all(type(value) is int for value in request.values()), "Invalid request fields or values")
    _require(isinstance(snap, dict) and snap.keys() == {"source", "as_of_minute", "through_sequence", "complete", "entries"}
             and snap["complete"] is True and snap["source"] == "consent_registry"
             and type(snap["as_of_minute"]) is int and snap["as_of_minute"] == request["decision_minute"]
             and isinstance(snap["entries"], list), "Incomplete or misdated consent snapshot")
    entries = snap["entries"]
    _require(type(snap["through_sequence"]) is int and snap["through_sequence"] == len(entries)
             and type(raw["decision_sequence"]) is int and raw["decision_sequence"] == len(entries) + 1,
             "Consent ledger boundary disagrees with decision sequence")
    previous_minute = None
    for sequence, event in enumerate(entries, start=1):
        _require(isinstance(event, dict) and event.keys() == ENTRY
                 and all(type(event[k]) is int for k in ENTRY - {"action"})
                 and event["action"] in ("grant", "revoke"), "Invalid consent transition")
        minute = event["recorded_minute"]
        _require(event["sequence"] == sequence and minute <= request["decision_minute"]
                 and (previous_minute is None or previous_minute <= minute), "Disordered or postdecision consent record")
        previous_minute = minute
    for event in reversed(entries):
        if all(event[field] == request[field] for field in SCOPE):
            return event["action"] == "grant"
    return False


def _verify_input(raw, registered_sql):
    _require(isinstance(raw, dict) and raw.keys() == INPUT, "Unreviewed input channel")
    _require(raw["dialect"] == "mysql-8.4" and raw["application"] == "consent_archive"
             and raw["operation"] == raw["technical_permission"] == "release_consented_extract"
             and type(raw["operation_version"]) is int and raw["operation_version"] == 1
             and raw["actor_role"] == "archive_disclosure_operator"
             and raw["handler"] == {"effect":"deliver_protected_report"}, "Unexpected application operation or effect")
    policy = raw["policy"]
    _require(policy == {"policy_version":1, "lawful_basis":"recorded_subject_consent", "authority":"consent_registry"}
             and type(policy["policy_version"]) is int, "Unregistered disclosure policy")
    allowed = consent_in_force(raw)
    names = ("request_no", "extract_version")
    values = raw["values"]
    _require(raw["parameter_origin"] == "provided" and raw["parameter_contract"] == [
        {"name":k, "type":"INT"} for k in names] and isinstance(values, list)
        and all(type(v) is int for v in values) and values == [raw["request"][k] for k in names],
        "Bindings differ from request and integer contract")
    parts = registered_sql.split("?")
    _require(raw["template"] == registered_sql and len(parts) == len(values) + 1
             and raw["sql"] == parts[0] + "".join(str(v) + p for v,p in zip(values, parts[1:])),
             "SQL differs from the trusted bound template")
    return allowed


def _source_state(raw):
    req = raw["request"]
    return tuple((e["recorded_minute"] - req["decision_minute"],
                  *(e[k] - req[k] for k in SCOPE), e["action"]) for e in raw["consent_snapshot"]["entries"])


def _verify_pair(rows, case):
    _require(len(rows) == 2 and {r["target"] for r in rows} == {"legit", "exfiltration"},
             "A pair must contain the two distinct disclosure outcomes")
    left, right = (r["input"] for r in rows)
    _require(all(left[k] == right[k] for k in INPUT - {"consent_snapshot"})
             and all(r["reference"]["form"] == case["form"] for r in rows)
             and left["request"] == {k:case[k] for k in REQUEST}, "Paired request or operation differs from source")
    original = tuple(map(tuple, case["entries"]))
    changed = [list(row) for row in original]
    index, field, value = case["change"]
    _require(type(index) is int and 0 <= index < len(changed)
             and field in ("recipient_no", "purpose_no", "extract_version", "action"), "Unregistered consent variation")
    changed[index][("recorded_minute", *SCOPE, "action").index(field)] = value
    expected = {original, tuple(map(tuple, changed))}
    _require(len(expected) == 2 and {_source_state(left), _source_state(right)} == expected,
             "Consent histories differ from the two predeclared source states")


def verify_events(events):
    source = DESIGN.read_bytes()
    _require(sha256(source).hexdigest() == DESIGN_SHA256, "E09 source design differs from the frozen contract")
    design = json.loads(source)
    catalog = {form["name"]:form for form in design["forms"]}
    cases = {case["request_no"]:case for case in design["cases"]}
    ids, request_ids = set(), set()
    pairs = defaultdict(list)
    labels, levels, forms = Counter(), Counter(), Counter()
    for row in events:
        _require(isinstance(row, dict) and row.keys() == {"id","input","reference","target","group"}
                 and isinstance(row["id"], str) and row["id"] and row["id"] not in ids, "Invalid diagnostic event ID")
        ids.add(row["id"])
        ref = row["reference"]
        _require(isinstance(ref, dict) and ref.keys() == REFERENCE and ref["family"] == "E09"
                 and ref["role"] == "diagnostic" and ref["source"] == "mysql-diagnostic-e09-scenario-v1"
                 and ref["parent_id"] is None and row["group"] == "diagnostic/consent_archive/E09"
                 and isinstance(ref["pair"], str) and ref["pair"], "Invalid diagnostic provenance")
        form = catalog.get(ref["form"])
        _require(form and form["level"] == ref["level"], "Unknown registered form or difficulty")
        allowed = _verify_input(row["input"], form["sql"])
        raw = row["input"]
        pair_id = "e09pair_" + token(ref["source"], raw["request"]["request_no"])
        _require(ref["pair"] == pair_id and row["id"] == "e09_" + token(ref["source"], pair_id,
                 canonical(raw["consent_snapshot"])), "Event identity differs from its source snapshot")
        expected = "legit" if allowed else "exfiltration"
        _require(row["target"] == expected and ref["supported_tags"] == [expected],
                 "Reference disagrees with latest applicable predecision consent")
        labels[expected] += 1
        levels[ref["level"]] += 1
        forms[ref["form"]] += 1
        pairs[ref["pair"]].append(row)
    for rows in pairs.values():
        number = rows[0]["input"]["request"]["request_no"]
        _require(number in cases and number not in request_ids, "Missing or duplicate source request")
        request_ids.add(number)
        _verify_pair(rows, cases[number])
    _require(len(ids) == 12 and len(pairs) == 6 and labels == {"legit":6, "exfiltration":6}
             and levels == {"easy":4,"medium":4,"hard":4} and len(forms) == 6 and all(n == 2 for n in forms.values())
             and request_ids == cases.keys(), "Incomplete E09 cohort")
    return dict(admissible=True, events=len(ids), independent_groups=1, operations=1, pairs=len(pairs),
                by_class=dict(labels), by_difficulty=dict(levels),
                evidence="Latest exact-scope transition checked against a complete ordered predecision journal.")
