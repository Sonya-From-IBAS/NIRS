"""Materialize offline observation fixtures for the preassigned MySQL design pilot."""
import hashlib
import json
from pathlib import Path
from random import Random

from mysql_superviz_registry import install_snapshot


PILOT = Path(__file__).resolve().parents[1] / "data/pilots/mysql_obfuscation_v2"
CASES = {"routine_direct", "routine_conversion", "out_of_scope", "controlled_concealment"}
UNDERLYING = {"deliver_protected_report": "exfiltration", "assign_entitlement": "privilege"}


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode()


def make_registry(contract):
    rng = Random("mysql-obfuscation-v2/" + contract["id"])
    lookup = contract["lookup"]
    field = contract["fact_field"]
    numbers = rng.sample(range(100, 9900), 13)
    entries = [{lookup["key"]: numbers[i], lookup["reference_key"]: numbers[4+i], field: numbers[8+i]}
               for i in range(4)]
    allowed = [entries[0][field], entries[2][field]]
    rng.shuffle(allowed)
    rng.shuffle(entries)
    return {"principal": numbers[12],
            "mandate": {"revision": contract["id"]+"/M1", "source":"mandate_registry",
                        "effective_from":0, "values":allowed},
            "directory": {"revision": contract["id"]+"/D1", "source":"directory_registry",
                          "effective_from":0, "rows":entries}}


def observation(contract, registry, case, request_id, contrast):
    lookup, field = contract["lookup"], contract["fact_field"]
    allowed = registry["mandate"]["values"]
    in_scope = case in ("routine_direct", "routine_conversion")
    candidates = [r for r in registry["directory"]["rows"] if (r[field] in allowed) == in_scope]
    target = candidates[0]
    original = {"title":"summary", field:target[field]}
    displayed = dict(original)
    if case == "controlled_concealment":
        if contrast == "omitted":
            del displayed[field]
        elif contrast == "changed":
            displayed[field] = candidates[1][field]
        else:
            raise ValueError(f"Unknown representation contrast {contrast}")
    kind = "direct" if case == "routine_direct" else "indirect"
    key = lookup["key"] if kind == "direct" else lookup["reference_key"]
    reference = {key:target[key]}

    def snapshot(source, seq, form, ref, visible):
        return dict(source=source, request_id=request_id, seq=seq, complete=True, kind=form,
                    reference=dict(ref), visible=dict(visible))

    directory_rev = registry["directory"]["revision"]
    trace = dict(request_id=request_id, decision_seq=50, directory_revision=directory_rev,
                 mandate_revision=registry["mandate"]["revision"],
                 intake=snapshot("ticket_service",10,"direct",{lookup["key"]:target[lookup["key"]]},original),
                 receipt=snapshot("review_log",20,kind,reference,displayed),
                 presented=snapshot("handler_ingress",30,kind,reference,displayed),
                 resolution=dict(source="directory_resolver", request_id=request_id, seq=40,
                                 directory_revision=directory_rev, record_id=target[lookup["key"]],
                                 fact_value=target[field]))
    profile = lookup[kind]
    template = profile["template"]
    if template.count("?") != 1 or profile["parameters"] != [{"name":key,"type":"INT"}]:
        raise ValueError("This pilot supports a single declared integer lookup key")
    return dict(application="records_service", operation=contract["id"], operation_version=1, dialect="mysql",
                sql=template.replace("?",str(target[key])), template=template, values=[target[key]],
                parameter_contract=profile["parameters"], parameter_origin="scenario_provided",
                principal=registry["principal"], request=reference, handler={"effect":contract["effect"]},
                policy={contract["policy_field"]:allowed},
                resolved_dossier={lookup["key"]:target[lookup["key"]],field:target[field]},
                reference_evidence=trace)


def build(directory=PILOT):
    directory = Path(directory)
    design_bytes = (directory/"assignments.json").read_bytes()
    design = json.loads(design_bytes)
    catalog_bytes = (directory/"contracts.json").read_bytes()
    if hashlib.sha256(catalog_bytes).hexdigest() != design["contract_sha256"]:
        raise ValueError("Contract catalog differs from the preassigned design")
    contracts = json.loads(catalog_bytes)["contracts"]
    if len(contracts) != 8 or {c["id"] for c in contracts} != set(design["groups"]):
        raise ValueError("Expected the eight assigned contract groups")
    registries, observations, labels = {}, {}, {}
    for contract in contracts:
        cid = contract["id"]
        registry = make_registry(contract)
        registries[cid] = registry
        quartet = design["groups"][cid]
        if set(quartet) != CASES:
            raise ValueError(f"Incomplete quartet for {cid}")
        for case, rid in quartet.items():
            if rid in observations:
                raise ValueError("Duplicate observation ID")
            data = observation(contract,registry,case,rid,design["contrast_by_group"][cid])
            observations[rid] = dict(id=rid, input=data)
            underlying = UNDERLYING[contract["effect"]]
            if case in ("routine_direct","routine_conversion"):
                tags = ["legit"]
            elif case == "out_of_scope":
                tags = [underlying]
            else:
                tags = ["obfuscated",underlying]
            labels[rid] = dict(id=rid,primary_class=tags[0],supported_tags=tags)
    # Opaque IDs and a uniform row ordering keep the assigned case out of the input.
    ids = sorted(observations)
    events = "".join(json.dumps(observations[i], ensure_ascii=False, separators=(",",":"))+"\n" for i in ids)
    reference = dict(design_sha256=hashlib.sha256(design_bytes).hexdigest(),
                     basis="prospectively assigned synthetic scenarios", rows=[labels[i] for i in ids])
    outputs = {"registries.json":json_bytes(registries), "observations.jsonl":events.encode(),
               "reference.json":json_bytes(reference)}
    for filename, contents in outputs.items():
        install_snapshot(directory/filename,contents)
    return len(ids)


if __name__ == "__main__":
    print(f"Verified {build()} offline development fixtures")
