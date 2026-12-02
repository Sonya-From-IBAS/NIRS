"""Verify the journal feature matrices on the separate pilot and replay development validation."""
import json

from audit_mysql_obfuscation_v2 import PILOT, build_audit
from check_mysql_policy_validation import read_predictions
from mysql_reference_features import REFERENCE_FEATURE_VERSION
from mysql_reference_model_input import VERSION, infer_legacy, prepare_model_input
from mysql_superviz_registry import install_snapshot
from storage import Storage
import train_mysql_grouped as grouped
import train_mysql_policy_repair as repair


OUT = repair.OUT / "reference_model_input_v1.json"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_quartets(prepared, positions, contracts, assignments):
    """Open group assignments after all candidate input matrices have been constructed."""
    names = prepared.feature_names
    fields = {name: col for col, name in enumerate(names)}
    checked = {}
    for operation, quartet in assignments["groups"].items():
        direct, routine, ordinary, masked = (positions[quartet[case]] for case in (
            "routine_direct", "routine_conversion", "out_of_scope", "controlled_concealment"))
        is_report = contracts[operation]["effect"] == "deliver_protected_report"
        contrast = assignments["contrast_by_group"][operation]
        for i in (direct, routine, ordinary, masked):
            expected = {
                "reference.effect_report": is_report,
                "reference.effect_entitlement": not is_report,
                "reference.mandate_known": True,
                "reference.outside_mandate": i in (ordinary, masked),
                "reference.representation_known": True,
                "reference.field_omitted": i == masked and contrast == "omitted",
                "reference.field_changed": i == masked and contrast == "changed",
                "reference.stage_known": True,
                "reference.by_review": i == masked,
                "reference.after_review": False,
            }
            require(set(fields) == set(expected), "Feature contract differs from the verified schema")
            for name, value in expected.items():
                require(prepared.reference[i, fields[name]] == int(value),
                        f"Unexpected {name} in operation {operation}")
        for stage, matrix in (("gate", prepared.gate), ("typer", prepared.typer)):
            prefix = matrix[:, :-len(names)]
            difference = matrix[masked] - matrix[ordinary]
            require((prefix[masked] != prefix[ordinary]).nnz == 0,
                    f"Existing {stage} columns unexpectedly separate the pair in {operation}")
            require(difference.nnz > 0 and
                    (matrix[:, -len(names):] != prepared.reference).nnz == 0,
                    f"Journal columns did not reach the {stage} matrix for {operation}")
        checked[operation] = contrast
    return checked


def replay_validation(bundle, validation, saved, contracts, registries):
    inputs = [r["input"] for r in validation]
    require(all("reference_evidence" not in row for row in inputs),
            "Validation cohort unexpectedly contains journal observations")
    candidate = prepare_model_input(bundle, inputs, contracts, registries)
    require(candidate.reference.nnz == 0, "Historical inputs acquired journal evidence")
    actual = infer_legacy(bundle, inputs)
    exact_scores = 0
    for row, output in zip(validation, actual, strict=True):
        expected = saved[row["id"]]
        require(output["predicted_class"] == expected["prediction"] and
                output["type_if_flagged"] == expected["type_if_flagged"] and
                output["gate_prediction"] == int(expected["gate_prediction"]),
                f"Legacy class decision changed for {row['id']}")
        delta = abs(output["gate_score"] - float(expected["gate_score"]))
        require(delta <= 1e-12, f"Legacy gate score changed for {row['id']}")
        exact_scores += int(delta == 0)
    return dict(rows=len(inputs), identical_decisions=len(actual), scores_within_1e_12=len(actual),
                exactly_equal_scores=exact_scores, nonzero_journal_features=candidate.reference.nnz)


def build(store):
    protocol, _ = repair.get_protocol(store)
    development = repair.existing_report(store, protocol)
    require(development is not None, "Registered development models are required")
    validation = grouped.read_role(store, "validation")
    require(repair.ids_digest(validation) == development["validation_ids_sha256"], "Validation cohort changed")
    saved = read_predictions(store.get_artifact(development["predictions"]), development["predictions"],
                             {r["id"]: r for r in validation}, development["models"])

    contracts = {c["id"]: c for c in json.loads((PILOT / "contracts.json").read_bytes())["contracts"]}
    registries = json.loads((PILOT / "registries.json").read_bytes())
    observations = [json.loads(line) for line in (PILOT / "observations.jsonl").read_bytes().splitlines()]
    inputs = [r["input"] for r in observations]
    positions = {r["id"]: i for i, r in enumerate(observations)}
    require(len(positions) == len(inputs) == 32 and len(contracts) == 8, "Unexpected pilot membership")
    bundles = {method: repair.load_model(store, method) for method in development["models"]}
    matrices = {method: prepare_model_input(bundle, inputs, contracts, registries)
                for method, bundle in bundles.items()}

    design_audit = build_audit()
    require(design_audit == json.loads((PILOT / "audit.json").read_bytes()), "Pilot integrity check failed")
    assignments = json.loads((PILOT / "assignments.json").read_bytes())
    models = {}
    for method, prepared in matrices.items():
        checked = check_quartets(prepared, positions, contracts, assignments)
        models[method] = dict(
            frozen_model_artifact=development["models"][method]["artifact"],
            gate_columns=prepared.gate.shape[1], type_columns=prepared.typer.shape[1],
            feature_names=list(prepared.feature_names), verified_contracts=checked,
            distinct_attack_pairs_gate=len(checked), distinct_attack_pairs_type=len(checked),
            routine_conversions_with_intact_field=len(checked),
            validation=replay_validation(bundles[method], validation, saved[method], contracts, registries))
    return dict(release=grouped.VERSION, input_version=VERSION, feature_version=REFERENCE_FEATURE_VERSION,
                validation_ids_sha256=development["validation_ids_sha256"],
                validation_predictions_sha256=development["predictions"],
                pilot_inputs_sha256=design_audit["source_sha256"], pilot_observations=len(inputs),
                fitted_on_pilot=False, models=models)


if __name__ == "__main__":
    report = build(Storage())
    install_snapshot(OUT, grouped.as_json(report))
    print(OUT)
    for name, result in report["models"].items():
        print(name, result["distinct_attack_pairs_gate"], result["distinct_attack_pairs_type"], result["validation"])
