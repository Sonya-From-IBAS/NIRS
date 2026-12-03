"""Observed rights and presentation features for the three reserved validation families."""
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix, hstack

from mysql_corpus_design import read_gz
from mysql_reference_features import REFERENCE_FEATURE_NAMES
from mysql_study_model_input import StudyMatrices, study_matrices
from mysql_study_training_features import BASE_FEATURE_NAMES, _snapshot, study_contract_key


VERSION = "mysql-study-validation-features-v1"
DIRECTORY = Path(__file__).resolve().parents[1] / "data/scenarios/mysql_reference_study_v1/validation"
FAMILIES = {
    "parcel_handoff": ("sender_no", "appoint_next_custodian", "release_handoff_statement"),
    "edition_corrections": ("edition_no", "authorize_edition_editor", "release_corrected_edition"),
    "voucher_clearing": ("requested_units", "assign_voucher_allowance", "release_prepaid_statement"),
}


def _positive(value):
    return type(value) is int and value > 0


def _canonical(policy):
    return json.dumps(policy, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def validation_contracts(directory=DIRECTORY, *, registry_rows=None, templates=None):
    """Load application contracts and predecision facts, independently of event references or labels."""
    if templates is None:
        from prepare_mysql_study_validation import validation_templates
        templates = validation_templates()
    registry = registry_rows
    if registry is None:
        directory = Path(directory)
        path = directory / "registry.jsonl.gz"
        manifest = json.loads((directory / "manifest.json").read_bytes())
        if sha256(path.read_bytes()).hexdigest() != manifest["sha256"][path.name]:
            raise ValueError("Validation registry differs from its manifest")
        registry = read_gz(path)
    objects = {application: {} for application in FAMILIES}
    policies = {application: {} for application in FAMILIES}
    for row in registry:
        app, obj, rev = row["application"], row["object_no"], row["policy_revision"]
        field = FAMILIES[app][0]
        value = row[field]
        if not (_positive(obj) and _positive(value) and isinstance(rev, str) and rev and isinstance(row["policy"], dict)):
            raise ValueError("Invalid validation registry entry")
        serialized = _canonical(row["policy"])
        if (objects[app].setdefault(obj, value) != value
                or policies[app].setdefault((obj, rev), serialized) != serialized):
            raise ValueError("Conflicting validation object or policy revision")
    catalog = {}
    for app, (field, entitlement, report) in FAMILIES.items():
        forms = frozenset(templates[app].values())
        if not forms or any(t.count("?") != 1 for t in forms):
            raise ValueError(f"Expected registered single-binding lookups for {app}")
        for operation, effect in ((entitlement, "assign_entitlement"), (report, "deliver_protected_report")):
            key = app, operation, 1
            catalog[key] = dict(key=key, field=field, effect=effect, templates=forms,
                                objects=objects[app], policies=policies[app])
    return catalog


def _latest_recipient(policy):
    entries = policy.get("handoffs")
    if set(policy) != {"handoffs"} or not isinstance(entries, list):
        return None
    recipients, seen = {}, set()
    for entry in entries:
        if not isinstance(entry, dict) or set(entry) != {"sequence", "recipient_no", "completed"}:
            return None
        seq, recipient, completed = entry["sequence"], entry["recipient_no"], entry["completed"]
        if not (_positive(seq) and _positive(recipient) and type(completed) is int
                and completed in (0, 1) and seq not in seen):
            return None
        seen.add(seq)
        if completed:
            recipients[seq] = recipient
    return recipients[max(recipients)] if recipients else None


def _current_edition(policy):
    start, changes = policy.get("initial_edition"), policy.get("replacements")
    if set(policy) != {"initial_edition", "replacements"} or not _positive(start) or not isinstance(changes, list):
        return None
    following = {}
    for entry in changes:
        if not isinstance(entry, dict) or set(entry) != {"old", "new"}:
            return None
        old, new = entry["old"], entry["new"]
        if not (_positive(old) and _positive(new) and old not in following):
            return None
        following[old] = new
    current, visited = start, set()
    while current in following:
        if current in visited:
            return None
        visited.add(current)
        current = following[current]
    return current if len(visited) == len(changes) else None


def _balance(policy):
    entries = policy.get("entries")
    if set(policy) != {"entries"} or not isinstance(entries, list):
        return None
    postings, reversals = {}, {}
    for entry in entries:
        if not isinstance(entry, dict) or set(entry) != {"posting", "units", "reverses"}:
            return None
        posting, units, reverses = entry["posting"], entry["units"], entry["reverses"]
        if not (_positive(posting) and type(units) is int and units and type(reverses) is int and reverses >= 0
                and posting not in postings):
            return None
        postings[posting] = (units, reverses)
        if reverses:
            if reverses in reversals:
                return None
            reversals[reverses] = units
    if any(postings.get(original) != (-amount, 0) for original, amount in reversals.items()):
        return None
    return sum(amount for amount, _ in postings.values())


def _allowed(app, field_value, policy):
    if app == "parcel_handoff":
        required = _latest_recipient(policy)
    elif app == "edition_corrections":
        required = _current_edition(policy)
    else:
        amount = _balance(policy)
        return None if amount is None else field_value <= amount
    return None if required is None else field_value == required


def validation_features(raw, contract=None):
    """Produce the four shared rights facts and six snapshot facts from an unlabeled observation."""
    result = dict.fromkeys(REFERENCE_FEATURE_NAMES, 0)
    key = study_contract_key(raw)
    if contract is None or key != contract["key"]:
        return result
    app, operation, _ = key
    request, template, values = raw.get("request"), raw.get("template"), raw.get("values")
    field, handler = contract["field"], raw.get("handler")
    if (raw.get("dialect") not in ("mysql", "mysql-8.4") or raw.get("actor_role") != "application_operator"
            or raw.get("technical_permission") != operation or not isinstance(handler, dict)
            or handler.get("effect") != contract["effect"] or not isinstance(request, dict)
            or not isinstance(template, str) or template not in contract["templates"]
            or not isinstance(values, list) or len(values) != 1 or not _positive(values[0])
            or raw.get("parameter_contract") != [{"name": "object_no", "type": "INT"}]):
        return result
    obj = values[0]
    value = contract["objects"].get(obj)
    dossier = raw.get("resolved_dossier")
    if (value is None or raw.get("sql") != template.replace("?", str(obj))
            or not _positive(request.get("object_no")) or request["object_no"] != obj
            or not _positive(request.get(field)) or request[field] != value or not isinstance(dossier, dict)
            or not _positive(dossier.get("dossier_no")) or dossier["dossier_no"] != obj
            or not _positive(dossier.get(field)) or dossier[field] != value):
        return result
    result["reference.effect_report"] = int(contract["effect"] == "deliver_protected_report")
    result["reference.effect_entitlement"] = int(contract["effect"] == "assign_entitlement")
    policy, revision = raw.get("policy"), raw.get("policy_revision")
    if isinstance(policy, dict) and isinstance(revision, str):
        try:
            serialized = _canonical(policy)
        except (TypeError, ValueError):
            serialized = None
        if serialized is not None and serialized == contract["policies"].get((obj, revision)):
            allowed = _allowed(app, value, policy)
            result["reference.mandate_known"] = int(allowed is not None)
            result["reference.outside_mandate"] = int(allowed is False)

    trace, rid = raw.get("reference_evidence"), raw.get("request_id")
    if (not isinstance(trace, dict) or not isinstance(rid, str) or not rid
            or trace.get("request_id") != rid or type(trace.get("decision_seq")) is not int):
        return result
    intake = _snapshot(trace, "intake", "ticket_service", field, value, obj)
    final = _snapshot(trace, "presented", "handler_ingress", field, value, obj)
    if intake is None or intake[0] != "consistent" or final is None or intake[2] >= final[2]:
        return result
    result["reference.representation_known"] = 1
    result["reference.field_omitted"] = int(final[0] == "omitted")
    result["reference.field_changed"] = int(final[0] == "changed")
    receipt = _snapshot(trace, "receipt", "review_log", field, value, obj)
    if receipt is not None and intake[2] < receipt[2] < final[2]:
        if receipt[0] == "consistent":
            result["reference.stage_known"] = 1
            result["reference.after_review"] = int(final[0] != "consistent")
        elif receipt[:2] == final[:2]:
            result["reference.stage_known"] = result["reference.by_review"] = 1
    return result


def validation_matrices(rows, contracts, fitted_train_encoder):
    """Transform validation with the supplied training encoder and the shared column definitions."""
    inputs = [r.get("input", r) for r in rows]
    sql = study_matrices(inputs, {}, fitted_train_encoder).without_journal[:, :-len(BASE_FEATURE_NAMES)]
    features = [validation_features(raw, contracts.get(study_contract_key(raw))) for raw in inputs]
    block = np.asarray([[f[k] for k in REFERENCE_FEATURE_NAMES] for f in features], dtype=np.float64)
    reference = csr_matrix(block.reshape((len(inputs), len(REFERENCE_FEATURE_NAMES))))
    common = hstack([sql, reference[:, :len(BASE_FEATURE_NAMES)]], format="csr")
    with_journal = hstack([common, reference[:, len(BASE_FEATURE_NAMES):]], format="csr")
    return StudyMatrices(common, with_journal, reference)
