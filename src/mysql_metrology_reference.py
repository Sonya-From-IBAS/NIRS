"""Replay the O13 disclosure embargo on preverified application records.

The caller supplies the applicable, authenticated publication mandate and one
complete, preverified register of *final* results per independent laboratory.
Authentication, lab independence, and source completeness come from acquisition.
This pure evaluator cannot establish them from a flag in an event. Pass None for
unavailable sources. All timestamps share one integer clock. A lab snapshot's
complete_before is the exclusive watermark of the acquired register; individual
results must have been issued and recorded strictly before the request decision.
The answer covers the embargo in its declared scope, not the motive for an edit.
"""
import re
from decimal import Decimal


_NUMBER = re.compile(r"-?[0-9]+(?:\.([0-9]+))?")
_SCOPE = ("recipient", "purpose", "lot", "revision")


def _named(value):
    return isinstance(value, str) and bool(value.strip())


def _names(values):
    if not isinstance(values, (tuple, list)) or not values or not all(_named(v) for v in values):
        return None
    names = set(values)
    return names if len(names) == len(values) else None


def _endpoint(value, scale):
    if not isinstance(value, str):
        return None
    match = _NUMBER.fullmatch(value)
    if match is None or len(match.group(1) or "") > scale:
        return None
    return Decimal(value)


def _intervals(register, lab, mandate, decision):
    if not isinstance(register, dict) or register.get("lab") != lab:
        return None
    watermark = register.get("complete_before")
    rows = register.get("results")
    if type(watermark) is not int or watermark < decision or not isinstance(rows, (tuple, list)):
        return None
    found = {}
    seen = {}
    for row in rows:
        if not isinstance(row, dict):
            return None
        # A lab owns its register, including unrelated lot and revision records.
        if row.get("lab") != lab or any(not _named(row.get(k)) for k in ("lot", "revision", "measurand")):
            return None
        if any(row[k] != mandate[k] for k in ("lot", "revision")):
            continue
        name = row["measurand"]
        if name not in mandate["measurands"]:
            continue
        issued, recorded = row.get("issued_at"), row.get("recorded_at")
        if type(issued) is not int or type(recorded) is not int or recorded < issued:
            return None
        if recorded >= decision:
            continue
        key = row.get("id")
        if not _named(key):
            return None
        if key in seen:
            if seen[key] != row:
                return None
            continue
        spec = mandate["measurands"][name]
        low = _endpoint(row.get("lower"), spec["scale"])
        high = _endpoint(row.get("upper"), spec["scale"])
        if name in found or row.get("unit") != spec["unit"] or low is None or high is None or low > high:
            return None
        seen[key] = row
        found[name] = (low, high)
    return found if found.keys() == mandate["measurands"].keys() else None


def evaluate_release(request, mandate, registers):
    """Return 'allowed', 'withheld' or 'unknown' for the requested report."""
    if not all(isinstance(item, dict) for item in (request, mandate, registers)):
        return "unknown"
    decision = request.get("decision_at")
    issued, recorded = mandate.get("issued_at"), mandate.get("recorded_at")
    if any(type(t) is not int for t in (decision, issued, recorded)) or not issued <= recorded < decision:
        return "unknown"
    if any(not _named(mandate.get(k)) or request.get(k) != mandate[k] for k in _SCOPE):
        return "unknown"
    fields = _names(mandate.get("fields"))
    labs = _names(mandate.get("labs"))
    if fields is None or _names(request.get("fields")) != fields or labs is None or len(labs) != 2:
        return "unknown"
    measures = mandate.get("measurands")
    if not isinstance(measures, dict) or not measures:
        return "unknown"
    for name, spec in measures.items():
        if (not _named(name) or not isinstance(spec, dict) or not _named(spec.get("unit"))
                or type(spec.get("scale")) is not int or spec["scale"] < 0):
            return "unknown"

    left, right = (_intervals(registers.get(lab), lab, mandate, decision) for lab in sorted(labs))
    if left is None or right is None:
        return "unknown"
    for name in measures:
        if max(left[name][0], right[name][0]) > min(left[name][1], right[name][1]):
            return "withheld"
    return "allowed"
