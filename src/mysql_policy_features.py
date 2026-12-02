"""Relations between the submitted/resolved request and the pre-decision mandate.

The vocabulary describes fields in the application input contract. No operation,
application, scenario ID, author label or post-execution state enters the output.
"""
import math
from collections import Counter


# A field can have different names on the request and mandate sides. Only
# documented equivalents share a slot; for instance a service principal is
# distinct from a beneficiary, and a response endpoint from its audience.
SLOTS = {
    "scope": ("object_scope", "row_scope", "permitted_scopes"),
    "role": ("role_id", "requested_role", "assignable_roles", "assignable_role_ids"),
    "beneficiary": ("beneficiary", "eligible_beneficiaries"),
    "audience": ("audience", "permitted_audiences"),
    "field": ("field_id", "response_field", "allowed_projection", "publishable_fields",
              "readable_fields", "readable_field_ids"),
    "metric": ("metric_id", "reported_metric", "permitted_metrics", "publishable_metrics",
               "readable_metrics", "readable_metric_ids"),
    "effect": ("handler_effect", "permitted_effects"),
    "level": ("access_level", "allowed_levels"),
    "operator": ("operator", "delegated_operators"),
    "purpose": ("purpose", "permitted_purposes"),
    "resource": ("linked_resource", "readable_resources"),
    "recipient": ("recipient", "recipient_id", "report_recipients", "approved_recipients",
                  "eligible_recipients"),
    "collection": ("collection_no", "permitted_collections"),
    "reader": ("reader_no", "permitted_readers"),
    "request": ("request_id", "approved_request_ids"),
    "deputy": ("deputy_id", "eligible_deputies"),
    "object": ("object_id", "assignable_objects"),
    "redelegation": ("requested_redelegation", "may_redelegate"),
    "decision_day": ("decision_day", "as_of", "as_of_day"),
    "first_day": ("first_day",), "last_day": ("last_day",),
    "file": ("file", "approval_file"),
    "version": ("version",), "application_no": ("application_no",),
    "queue": ("queue_no",), "shift": ("shift_no",), "edition": ("edition_no",),
    "workspace": ("workspace",),
}
FIELD_SLOT = {field: slot for slot, fields in SLOTS.items() for field in fields}
MANDATE_RECORD = {"signoff": {"application_no", "version", "signed_on"}}
ALTERNATIVE_RECORDS = {
    "assignments": {"shift_no", "queue_no", "first_day", "last_day"},
    "schedule": {"edition_no", "audience", "release_day"},
}
INTERVALS = ({"valid_from", "valid_through"}, {"from_day", "through_day"})

# Each comparison accepts a request value and a mandate boundary. An interval
# endpoint takes precedence over an instant if both are supplied.
BOUNDS = {
    "valid_from": ("lower", ("first_day", "decision_day")),
    "from_day": ("lower", ("first_day", "decision_day")),
    "first_day": ("lower", ("first_day", "decision_day")),
    "valid_through": ("upper", ("last_day", "decision_day")),
    "through_day": ("upper", ("last_day", "decision_day")),
    "last_day": ("upper", ("last_day", "decision_day")),
    "valid_until": ("upper", ("last_day", "decision_day")),
    "signed_on": ("lower", ("decision_day",)),
    "release_day": ("lower", ("decision_day",)),
    "maximum_redelegation": ("upper", ("redelegation",)),
    "max_redelegation": ("upper", ("redelegation",)),
}


def _scalar(value):
    return isinstance(value, (bool, int)) or (isinstance(value, str) and bool(value.strip())) or (
        isinstance(value, float) and math.isfinite(value))


def _number(value):
    return type(value) is int or (type(value) is float and math.isfinite(value))


def _equal(left, right):
    return left == right and isinstance(left, bool) == isinstance(right, bool)


def _compare(name, mandate, facts):
    if name in BOUNDS:
        kind, slots = BOUNDS[name]
        observed = next((facts[k] for k in slots if k in facts), None)
        if _number(observed) and _number(mandate):
            return kind, observed >= mandate if kind == "lower" else observed <= mandate
        return None
    slot = FIELD_SLOT.get(name)
    if slot not in facts:
        return None
    value = facts[slot]
    if isinstance(mandate, list):
        if all(_scalar(v) for v in mandate):
            return "membership", any(_equal(value, candidate) for candidate in mandate)
    elif _scalar(mandate):
        return "equality", _equal(value, mandate)
    return None


def _comparisons(policy, facts):
    """Keep attributes together when a policy lists alternative mandate records."""
    result = []
    unknown = sum(len(pair.difference(policy)) for pair in INTERVALS if pair.intersection(policy))
    for key, value in policy.items():
        if key in MANDATE_RECORD and isinstance(value, dict):
            found, missing = _comparisons(value, facts)
            result.extend(found)
            unknown += missing + len(MANDATE_RECORD[key].difference(value))
        elif key in ALTERNATIVE_RECORDS and isinstance(value, list) and value and all(isinstance(item, dict) for item in value):
            options = []
            for item in value:
                row, missing = _comparisons(item, facts)
                options.append((row, missing + len(ALTERNATIVE_RECORDS[key].difference(item))))
            # Use the most consistent comparable alternative. Requiring a
            # result from one row prevents combining approvals from two rows.
            eligible = [(row, missing) for row, missing in options if row]
            if eligible:
                selected, missing = max(eligible, key=lambda option: (
                    sum(ok for _, ok in option[0]), -sum(not ok for _, ok in option[0]),
                    -option[1], sorted(option[0])))
                result.extend(selected)
                unknown += missing
            else:
                unknown += 1
        else:
            comparison = _compare(key, value, facts)
            if comparison is not None:
                result.append(comparison)
            else:
                unknown += 1
    return result, unknown


def policy_features(observed_input):
    """Return invariant comparison features, or {} if no comparison is possible.

    Request fields and resolved application records are available before the
    authorization decision. One resolved record supplies the business facts
    when present. Raw identity values are used within the event for equality
    only. Composite constraints outside the implemented contract return unknown.
    """
    policy = observed_input.get("policy")
    if not isinstance(policy, dict) or not policy:
        return {}
    request = observed_input.get("request")
    request = request if isinstance(request, dict) else {}
    card = observed_input.get("resolved_card")
    dossier = observed_input.get("resolved_dossier")
    resolved = [d for d in (card, dossier) if isinstance(d, dict) and d]
    if len(resolved) > 1:
        return {}
    record = resolved[0] if resolved else request
    facts, ambiguous = {}, set()
    for field, value in record.items():
        if field in FIELD_SLOT and _scalar(value):
            slot = FIELD_SLOT[field]
            if slot in facts and not _equal(facts[slot], value):
                ambiguous.add(slot)
            facts[slot] = value
    for slot in ambiguous:
        facts.pop(slot)
    relations, unknown = _comparisons(policy, facts)
    if not relations:
        return {}
    failures = sum(not ok for _, ok in relations)
    result = {
        "evidence.comparisons": len(relations),
        "evidence.uncompared_clauses": unknown,
        "evidence.agreements": len(relations) - failures,
        "evidence.disagreements": failures,
        "evidence.agreement_fraction": 1 - failures / len(relations),
    }
    counts = Counter((kind, ok) for kind, ok in relations)
    for kind, ok in counts:
        suffix = "agrees" if ok else "disagrees"
        result[f"relation.{kind}.{suffix}"] = counts[kind, ok]
    # Handler effects describe what the operation does for both members of
    # a legitimate/attack pair. Do not infer the effect from its name or ID.
    handler = observed_input.get("handler")
    if isinstance(handler, dict):
        effect = handler.get("effect")
        if effect in ("assign_entitlement", "deliver_protected_report"):
            result["handler.changes_entitlement"] = int(effect == "assign_entitlement")
            result["handler.delivers_report"] = int(effect == "deliver_protected_report")
    if resolved:
        result["reference.resolved_record"] = 1
        direct = any(key in FIELD_SLOT and key in request and request[key] == value
                     for record in resolved for key, value in record.items())
        result["reference.direct_business_field"] = int(direct)
    return result
