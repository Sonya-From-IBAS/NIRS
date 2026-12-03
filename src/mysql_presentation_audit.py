"""Local, synthetic application instrumentation for one numeric presentation field.

The component records its actor and action independently of authorization.
The policy snapshot comes from a separate caller at attribution time.
The fixture uses local adapter records. No SQL or ground-truth label is used.
"""

from collections.abc import Mapping
from dataclasses import dataclass


_SCOPE = ("request_id", "object_id", "field")
_TRANSITION = (*_SCOPE, "before", "after")


@dataclass(frozen=True)
class EditorGrant:
    """Predecision snapshot of the editor policy for one object's named field."""

    object_id: int | str
    field: str
    allowed_editors: frozenset[str]
    valid_from: int
    valid_until: int
    known_at: int
    complete: bool = True

    def covers(self, trace, event_at):
        return (self.complete is True
                and type(self.object_id) is type(trace["object_id"])
                and self.object_id == trace["object_id"] and self.field == trace["field"]
                and isinstance(self.allowed_editors, frozenset)
                and all(isinstance(actor, str) and actor.strip() for actor in self.allowed_editors)
                and all(type(t) is int for t in (self.valid_from, self.valid_until, self.known_at))
                and self.valid_from <= event_at < self.valid_until and self.known_at <= event_at)


def observe_transition(request_id, object_id, field, before, *, edit_actor=None,
                       encoded_value=None, event_at=20,
                       received_at=21, decision_at=40):
    """Run an edit or a decoder and capture the field snapshots and adapter receipt.

    An editor can change the presentation even if business policy prohibits
    that edit. This makes its actual effect and its authorization independently
    checkable. A decoder error is captured where parsing actually fails.
    """
    if (edit_actor is None) == (encoded_value is None):
        raise ValueError("Supply exactly one editing actor or encoded value")
    if not isinstance(request_id, str) or not request_id.strip():
        raise ValueError("A request identifier is required")
    if type(object_id) not in (int, str) or isinstance(object_id, str) and not object_id.strip():
        raise ValueError("An object identifier is required")
    if not isinstance(field, str) or not field.strip() or type(before) is not int:
        raise ValueError("Expected a named field with an initial integer value")
    if type(decision_at) is not int:
        raise ValueError("Expected an integer decision boundary")

    presentation = {field: before}
    scope = dict(request_id=request_id, object_id=object_id, field=field)
    trace = dict(scope, before=presentation[field], before_at=10,
                 after_at=30, decision_at=decision_at)
    adapter_input = presentation[field]
    if edit_actor is not None:
        if not isinstance(edit_actor, str) or not edit_actor.strip():
            raise ValueError("Expected the adapter's editing actor")
        del presentation[field]
        component, outcome = "presentation_editor", "field_removed"
    else:
        if not isinstance(encoded_value, str):
            raise ValueError("Expected a serialized integer string")
        component = "integer_decoder"
        try:
            presentation[field] = int(encoded_value, 10)
            outcome = "decoded"
        except ValueError:
            del presentation[field]
            outcome = "invalid_integer"

    receipt = dict(scope, before=adapter_input, after=presentation.get(field),
                   component=component, outcome=outcome, actor=edit_actor,
                   event_at=event_at, received_at=received_at)
    trace["after"] = presentation.get(field)
    return trace, [receipt]


def attribution(trace, receipts, grant, *, decision_at=40):
    """Attribute one scoped transition using predecision receipts and its grant.

    Supply receipts for the candidate transition and the trusted scoped grant
    as of the event. Incomplete evidence returns unknown. The four results
    describe the observed mechanism; they do not establish an SQL attack.
    """
    if not isinstance(trace, Mapping) or not isinstance(receipts, (tuple, list)) or not receipts:
        return "unknown"
    required = (*_TRANSITION, "before_at", "after_at", "decision_at")
    if not all(key in trace for key in required):
        return "unknown"
    if (not isinstance(trace["request_id"], str) or not trace["request_id"].strip()
            or type(trace["object_id"]) not in (int, str)
            or isinstance(trace["object_id"], str) and not trace["object_id"].strip()
            or not isinstance(trace["field"], str) or not trace["field"].strip()
            or type(trace["before"]) is not int or trace["after"] is not None):
        return "unknown"
    times = (trace["before_at"], trace["after_at"], trace["decision_at"], decision_at)
    if any(type(t) is not int for t in times) or not times[0] < times[1] < min(times[2:]):
        return "unknown"

    receipt = receipts[0]
    required = (*_TRANSITION, "component", "outcome", "actor", "event_at", "received_at")
    if not isinstance(receipt, Mapping) or not all(key in receipt for key in required):
        return "unknown"
    # Duplicated delivery of one receipt is harmless. Different receipts need
    # an independent history of transitions to assign a unique mechanism.
    if any(row != receipt for row in receipts[1:]):
        return "unknown"
    if any(type(trace[k]) is not type(receipt[k]) or trace[k] != receipt[k] for k in _TRANSITION):
        return "unknown"
    event_at, received_at = receipt["event_at"], receipt["received_at"]
    if (type(event_at) is not int or type(received_at) is not int
            or not trace["before_at"] < event_at <= trace["after_at"]
            or not event_at <= received_at < min(trace["decision_at"], decision_at)):
        return "unknown"

    source = (receipt["component"], receipt["outcome"])
    if source == ("integer_decoder", "invalid_integer") and receipt["actor"] is None:
        return "component_fault"
    if source == ("presentation_editor", "field_removed"):
        actor = receipt["actor"]
        if (isinstance(actor, str) and actor.strip() and isinstance(grant, EditorGrant)
                and grant.covers(trace, event_at)):
            return "approved_edit" if actor in grant.allowed_editors else "unapproved_edit"
    return "unknown"
