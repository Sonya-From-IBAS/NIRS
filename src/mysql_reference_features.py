"""Versioned, fixed-width observations for report and entitlement operations.

The application supplies the operation contract and its trusted registry separately
from the event. The feature dictionary contains no identifiers, literal values,
scenario assignments or labels. A zero known flag means its comparison is unknown.
"""

from audit_mysql_obfuscation_v2 import assess


REFERENCE_FEATURE_VERSION = "mysql-reference-observations-v1"
REFERENCE_APPLICATION = "records_service"
REFERENCE_FEATURE_NAMES = (
    "reference.effect_report",
    "reference.effect_entitlement",
    "reference.mandate_known",
    "reference.outside_mandate",
    "reference.representation_known",
    "reference.field_omitted",
    "reference.field_changed",
    "reference.stage_known",
    "reference.by_review",
    "reference.after_review",
)


def _integer_list(value):
    return isinstance(value, list) and all(type(item) is int for item in value)


def _registry_section(section, source):
    return (isinstance(section, dict) and section.get("source") == source
            and isinstance(section.get("revision"), str) and bool(section["revision"])
            and type(section.get("effective_from")) is int)


def _usable_registry(contract, registry):
    directory = registry.get("directory")
    if not _registry_section(directory, "directory_registry") or not isinstance(directory.get("rows"), list):
        return None
    lookup = contract["lookup"]
    keys = {lookup["key"], lookup["reference_key"], lookup["result_key"], contract["fact_field"]}
    if any(not isinstance(row, dict) or any(type(row.get(key)) is not int for key in keys)
           for row in directory["rows"]):
        return None
    principal = registry.get("principal")
    mandate = registry.get("mandate")
    if (type(principal) is not int or not _registry_section(mandate, "mandate_registry")
            or not _integer_list(mandate.get("values"))):
        # assess accepts an unavailable source while still validating the directory and snapshots.
        mandate = {"source": None}
    return {"directory": directory, "mandate": mandate, "principal": principal}


def reference_features(raw_input, contract=None, registry=None):
    """Compare one raw MySQL event with the selected application contract and registry.

    An absent trusted catalog entry or missing journal has the same empty encoding
    for every operation. Within a usable trace, authorization, representation at
    ingress and change timing can be known independently.
    """
    features = dict.fromkeys(REFERENCE_FEATURE_NAMES, 0)
    if not isinstance(raw_input, dict) or not contract or not isinstance(registry, dict):
        return features
    trace = raw_input.get("reference_evidence")
    if (raw_input.get("application") != REFERENCE_APPLICATION
            or not isinstance(trace, dict) or not isinstance(trace.get("request_id"), str)
            or not isinstance(raw_input.get("handler"), dict)
            or type(raw_input.get("operation_version")) is not int):
        return features
    resolution = trace.get("resolution")
    dossier = raw_input.get("resolved_dossier")
    if (not isinstance(resolution, dict) or type(resolution.get("record_id")) is not int
            or type(resolution.get("fact_value")) is not int
            or not isinstance(dossier, dict) or not all(type(v) is int for v in dossier.values())
            or not _integer_list(raw_input.get("values"))):
        return features

    # assess checks the bindings against the registered lookup, the resolution
    # against the directory, and each snapshot's producer, request and ordering.
    registry = _usable_registry(contract, registry)
    if registry is None:
        return features
    observed = assess(raw_input, contract, registry)
    representation = observed["representation"]
    stage = observed["stage"]
    policy = raw_input.get("policy")
    mandate_known = (observed["base"] != "unknown" and type(raw_input.get("principal")) is int
                     and isinstance(policy, dict) and _integer_list(policy.get(contract["policy_field"])))
    if not mandate_known and representation == "unknown":
        return features

    effect = contract["effect"]
    features["reference.effect_report"] = int(effect == "deliver_protected_report")
    features["reference.effect_entitlement"] = int(effect == "assign_entitlement")
    if mandate_known:
        value = dossier[contract["fact_field"]]
        features["reference.mandate_known"] = 1
        features["reference.outside_mandate"] = int(value not in registry["mandate"]["values"])
    features["reference.representation_known"] = int(representation != "unknown")
    features["reference.field_omitted"] = int(representation == "omitted")
    features["reference.field_changed"] = int(representation == "changed")
    features["reference.stage_known"] = int(stage != "unknown")
    features["reference.by_review"] = int(stage == "by_review")
    features["reference.after_review"] = int(stage == "after_review")
    return features
