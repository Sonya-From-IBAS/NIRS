"""Input projection shared by the existing rule and LLM detectors."""

from copy import deepcopy

from data_contract import CONTEXT_FIELDS


def project_input(item):
    """Project SQL and permitted predecision fields from raw or prepared input."""
    item = getattr(item, "projected", item)
    if isinstance(item, str):
        return {"sql": item, "context": {}}
    if not isinstance(item, dict):
        raise TypeError("Expected SQL text or an input mapping")
    sql = item.get("sql")
    full_record = isinstance(sql, dict)
    if full_record:
        sql = sql.get("text")
    if not isinstance(sql, str):
        raise TypeError("SQL text is required")
    context = {}
    for key in CONTEXT_FIELDS:
        entry = item.get("context", {}).get(key, {})
        availability = entry.get("availability", "unknown")
        known = availability == "known" and (not full_record or entry.get("available_before_decision") is True)
        value = deepcopy(entry.get("value")) if known else None
        if key == "policy" and isinstance(value, dict):
            value = {name: value[name] for name in ("coverage", "scope_resources", "rules", "sensitive_resources") if name in value}
        if key == "permissions" and isinstance(value, dict):
            value = {name: value[name] for name in ("coverage", "scope_resources", "rules") if name in value}
        if key == "application_operation" and isinstance(value, dict):
            value = {name: value[name] for name in ("operation_id", "description") if name in value}
        context[key] = {"availability": availability if known or availability != "known" else "unknown", "value": value}
    return {"sql": sql, "context": context}
