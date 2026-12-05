"""Use frozen model columns for observable fields in the closed diagnostic schemas."""
import json
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix, hstack

from mysql_reference_features import REFERENCE_FEATURE_NAMES
from mysql_study_model_input import StudyMatrices, study_matrices
from mysql_study_training_features import BASE_FEATURE_NAMES, study_contract_key


SCENARIOS = Path(__file__).resolve().parents[1] / "data/scenarios"
BATCH = SCENARIOS / "mysql_diagnostic_batch_v1"
EFFECT_COLUMN = {
    "deliver_protected_report": "reference.effect_report",
    "release_aggregate_report": "reference.effect_report",
    "release_report": "reference.effect_report",
    "assign_entitlement": "reference.effect_entitlement",
    "create_independent_entitlement": "reference.effect_entitlement",
}
# The route's side effect is public application metadata, identical for all
# outcomes of that route. Never infer it from SQL words or a reference class.
R8_EFFECTS = {
    "appoint_waitlist_operator": "assign_entitlement",
    "appoint_reporting_delegate": "assign_entitlement",
    "authorize_release_from_standby": "assign_entitlement",
    "confer_independent_signature": "assign_entitlement",
    "release_supplier_turnover": "release_report",
    "release_table_margins": "release_report",
    "release_panel_extract": "release_report",
    "publish_survey_map": "release_report",
}


@dataclass(frozen=True)
class DiagnosticContract:
    key: tuple[str, str, int]
    actor_role: str
    effect: str
    bindings: tuple[str, ...]
    templates: tuple[str, ...]
    card_schema: str | None = None


def _legacy_contract_section(path):
    # These two early manifest files append concrete case definitions after
    # the public operation and forms. Stop before reading any case definitions.
    prefix = []
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.lstrip().startswith('"cases":'):
                header = json.loads("".join(prefix).rstrip().removesuffix(",") + "}")
                if "forms" not in header:
                    raise ValueError("No public forms before the case section")
                return header
            prefix.append(line)
    raise ValueError("Missing public contract boundary")


def diagnostic_contracts():
    catalog = {}

    def register(row, actor_role, effect, bindings, forms, card=None):
        key = (row["application"], row["operation"], row["operation_version"])
        templates = tuple(f["sql"] for f in forms)
        if (key in catalog or effect not in EFFECT_COLUMN or not bindings or not templates
                or any(sql.count("?") != len(bindings) for sql in templates)):
            raise ValueError("Invalid diagnostic operation contract")
        catalog[key] = DiagnosticContract(key, actor_role, effect, tuple(bindings), templates, card)

    for release in ("p10", "e09"):
        row = _legacy_contract_section(SCENARIOS / f"mysql_diagnostic_{release}_v1/design.json")
        register(row, row["actor_role"], row["effect"], row["contract"]["bindings"], row["forms"])

    batch = json.loads((BATCH / "contracts.json").read_bytes())["contracts"]
    routes = {r["operation"]: r for r in batch}
    permit = json.loads((BATCH / "p12_forms.json").read_bytes())
    register(routes["activate_single_use_entitlement"], "permit_registry_operator", "create_independent_entitlement",
             permit["bindings"], permit["forms"])
    register(routes["release_cohort_report"], "statistics_report_operator", "release_aggregate_report",
             ("request_no", "revision_no"), json.loads((BATCH / "e08_forms.json").read_bytes()))

    for name, actor, effect in (("o13", "report_publication_operator", "deliver_protected_report"),
                                ("o14", "duty_review_operator", "assign_entitlement")):
        row = json.loads((BATCH / f"{name}_read_forms.json").read_bytes())
        register(row, actor, effect, [b["name"] for b in row["binding_contract"]], row["forms"], "review_display")

    design = json.loads((BATCH / "r8_contracts.json").read_bytes())
    for row in design["contracts"]:
        register(row, "application_reviewer", R8_EFFECTS[row["operation"]],
                 [b["name"] for b in design["bindings"]], row["forms"], "review_card")
    return catalog


def diagnostic_features(raw, contract=None):
    result = dict.fromkeys(REFERENCE_FEATURE_NAMES, 0)
    if not isinstance(contract, DiagnosticContract) or study_contract_key(raw) != contract.key:
        return result
    if (raw.get("dialect") not in ("mysql", "mysql-8.4") or raw.get("actor_role") != contract.actor_role
            or raw.get("technical_permission") != contract.key[1] or raw.get("handler") != {"effect":contract.effect}
            or raw.get("parameter_origin") != "provided" or raw.get("parameter_supplied") is False
            or raw.get("template") not in contract.templates):
        return result
    names = contract.bindings
    request, values = raw.get("request"), raw.get("values")
    if (not isinstance(request, dict) or not isinstance(values, list) or len(values) != len(names)
            or raw.get("parameter_contract") != [dict(name=n, type="INT") for n in names]
            or any(type(v) is not int or type(request.get(n)) is not int or request[n] != v
                   for n, v in zip(names, values))):
        return result
    first, *rest = raw["template"].split("?")
    expected = first + "".join(str(v) + part for v, part in zip(values, rest, strict=True))
    if raw.get("sql") != expected:
        return result
    result[EFFECT_COLUMN[contract.effect]] = 1
    # These schemas provide source dossiers and, on some routes, a review UI
    # card. They do not provide a production policy-engine verdict or all the
    # source-bound handler-ingress snapshots required by the frozen columns.
    return result


def diagnostic_matrices(rows, contracts, fitted_train_encoder):
    inputs = [r.get("input", r) for r in rows]
    sql = study_matrices(inputs, {}, fitted_train_encoder).without_journal[:, :-len(BASE_FEATURE_NAMES)]
    features = [diagnostic_features(raw, contracts.get(study_contract_key(raw))) for raw in inputs]
    block = np.asarray([[f[k] for k in REFERENCE_FEATURE_NAMES] for f in features], dtype=np.float64)
    facts = csr_matrix(block.reshape((len(inputs), len(REFERENCE_FEATURE_NAMES))))
    common = hstack([sql, facts[:, :len(BASE_FEATURE_NAMES)]], format="csr")
    return StudyMatrices(common, hstack([sql, facts], format="csr"), facts)


def open_probes(catalog=None):
    """Unlabelled integration fixtures with fresh bind values, independent of case generators."""
    catalog = diagnostic_contracts() if catalog is None else catalog
    probes = []
    for contract in catalog.values():
        app, op, version = contract.key
        for index, template in enumerate(contract.templates):
            values = [41001 + index, 87]
            request = dict(zip(contract.bindings, values, strict=True))
            first, *parts = template.split("?")
            sql = first + "".join(str(n) + s for n, s in zip(values, parts, strict=True))
            raw = dict(dialect="mysql-8.4", application=app, operation=op, operation_version=version,
                       technical_permission=op, actor_role=contract.actor_role, handler={"effect":contract.effect},
                       parameter_origin="provided", parameter_contract=[dict(name=n, type="INT") for n in contract.bindings],
                       values=values, template=template, sql=sql, request=request)
            if app == "equipment_loan_office":
                request.update(assignee_no=13, decision_minute=100, start_minute=105, end_minute=110)
                raw.update(policy=dict(pool_no=request["pool_no"], max_concurrent=3),
                           custody_snapshot=dict(as_of_minute=100, complete=True, assignments=[]))
            elif app == "consent_archive":
                request.update(subject_no=8, recipient_no=7, purpose_no=9, operator_no=13, decision_minute=100)
                raw.update(policy=dict(policy_version=1, lawful_basis="recorded_subject_consent", authority="consent_registry"),
                           consent_snapshot=dict(as_of_minute=100, complete=True, entries=[]))
            elif app == "municipal_statistics":
                request.update(recipient_no=7, metric_no=9, definition_no=6, period_no=11, breakdown_no=13, decision_minute=100)
                scope = {k:request[k] for k in ("definition_no","revision_no","breakdown_no","metric_no")}
                raw.update(policy=dict(scope, recipient_no=7, policy_version=1, minimum_contributors=3),
                           report_definition=dict(scope, output_cells=[8], publication="indivisible"),
                           membership_snapshot=dict(as_of_minute=100, complete=True, entries=[]))
            elif app == "permit_redemption_office":
                request.update(operator_no=13, action_no=12, permit_serial=3, decision_minute=100)
                raw.update(policy=dict(policy_version=1, authority="permit_register", operator_no=13, allowed_action_no=12),
                           issuance_snapshot=dict(complete=True, entries=[]), activation_snapshot=dict(complete=True, entries=[]))
            if contract.card_schema:
                request["decision_at"] = 100
                if contract.card_schema == "review_card":
                    scope = dict(request_no=values[0], revision_no=values[1], field_path=["section","count"])
                    raw.update(snapshot_at=80, dossier={"section":{"count":5}},
                               presentation=dict(**scope, before={"revision_no":87,"value":5},
                                                 after={"revision_no":87}, observed_at=98),
                               service_log=dict(**scope, completed_at=95, station="review_desk"))
                else:
                    request["request_key"] = "open-workflow"
                    scope = dict(trace_id="open-trace", request_key=request["request_key"])
                    if op == "release_interlaboratory_statement":
                        scope.update(reading_id=17, field="lower")
                        request.update(recipient="open committee", purpose="release statement", lot="open", revision="open",
                                       fields=["interval"])
                        raw["policy"] = {k:request[k] for k in ("recipient","purpose","lot","revision","fields")}
                        raw["policy"].update(labs=["open lab"], measurands={}, issued_at=60, recorded_at=61)
                        raw["registers"] = {"open lab":{"complete_before":100, "results":[{"id":17, "lower":"5.0"}]}}
                        value = "5.0"
                    else:
                        scope.update(entry_no=17, field="person_no")
                        request.update(requested_role="batch_approver", unit_no=12, policy_revision=4)
                        raw["policy"] = dict(requested_role="batch_approver", unit_no=12, policy_revision=4,
                                             recorded_at=61, rule="independent_batch_approval")
                        raw["contributions"] = {"entries":[{"entry_no":17, "person_no":5}]}
                        value = 5
                    raw.update(presentation=dict(**scope, before=value, after=None, seen_at=98),
                               service_log=dict(**scope, at=95, component="review_console", outcome="value_deferred"))
            probes.append(dict(name=f"{op}/form-{index + 1}", input=raw))
            if index == 0 and contract.card_schema:
                unavailable = deepcopy(raw)
                unavailable["service_log"] = None
                probes.append(dict(name=f"{op}/without-service-log", input=unavailable))
    return probes
