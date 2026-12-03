"""Audit observation semantics and class ambiguity on train and open validation only."""
from collections import Counter, defaultdict
from pathlib import Path
import json

from mysql_reference_features import REFERENCE_FEATURE_NAMES
from mysql_study_training_features import study_contract_key, study_features, training_contracts
from mysql_study_validation_features import validation_contracts, validation_features
from prepare_mysql_study_training import require, without_correlation
from register_mysql_study_training import PUBLIC_DOMAINS, VERSION as TRAIN, load_training
from register_mysql_study_validation import VERSION as VALIDATION, load_validation
from storage import Storage, canonical, digest


OUT = Path(__file__).resolve().parents[1] / "results/mysql_reference_transfer_audit/journal_parity.json"
SOURCES = {"intake": "ticket_service", "receipt": "review_log", "presented": "handler_ingress"}
BASE_ATTACKS = {"privilege", "exfiltration"}


def replay_snapshots(raw, field):
    """Reconstruct the six observed bits without labels, scenario assignments or either adapter."""
    trace = raw.get("reference_evidence")
    if trace is None:
        return "absent", (0, 0, 0, 0, 0, 0)
    require(isinstance(trace, dict) and trace.get("request_id") == raw.get("request_id")
            and bool(raw.get("request_id")), "Event and trace correlation differ")
    dossier = raw.get("resolved_dossier") or raw.get("resolved_card")
    require(isinstance(dossier, dict) and type(dossier.get(field)) is int, "Unresolved journal reference field")
    value = dossier[field]
    obj = dossier.get("dossier_no", dossier.get("card_no"))
    require(type(obj) is int and type(trace.get("decision_seq")) is int, "Missing object or decision sequence")
    previous_seq = -1
    values = {}
    for phase, source in SOURCES.items():
        if phase not in trace:
            continue
        snap = trace[phase]
        require(snap["request_id"] == raw["request_id"] and snap["source"] == source and
                type(snap["object_ref"]) is int and snap["object_ref"] == obj and snap["complete"] is True,
                "Unlinked or incomplete journal snapshot")
        require(type(snap["seq"]) is int and previous_seq < snap["seq"] < trace["decision_seq"],
                "Snapshots are unordered or outside the predecision interval")
        previous_seq = snap["seq"]
        visible = snap["visible"]
        require(isinstance(visible, dict) and (field not in visible or type(visible[field]) is int),
                "Invalid observed field type")
        values[phase] = visible.get(field)
    require("intake" in values and values["intake"] == value and len(values) in (2, 3), "Invalid initial observation")
    if "presented" not in values:
        return "partial", (0, 0, 0, 0, 0, 0)
    final = values["presented"]
    omitted, changed = final is None, final is not None and final != value
    has_receipt = "receipt" in values
    if has_receipt:
        require(values["receipt"] in (value, final), "Intermediate state has no supported attribution")
    early = has_receipt and values["receipt"] != value
    late = has_receipt and values["receipt"] == value and final != value
    return ("full" if has_receipt else "partial"), tuple(map(int, (True, omitted, changed, has_receipt, early, late)))


def describe(role, rows, catalog, adapter):
    evidence, public = [], Counter()
    for row in rows:
        raw, ref, target = row["input"], row["study_reference"], row["target"]
        require(ref["role"] == role, "Wrong release role")
        contract = catalog.get(study_contract_key(raw))
        observed = adapter(raw, contract)
        require(observed == row["study_features"], "Registered features differ from raw-input replay")
        if raw["application"].lower() in PUBLIC_DOMAINS:
            require(contract is None and not any(observed.values()) and ref["availability"] == "absent"
                    and raw.get("reference_evidence") is None, "Unexpected public journal or policy contract")
            public[target] += 1
            continue
        require(contract is not None and ref["target"] == target, "Missing context contract or reference")
        bits = tuple(observed[k] for k in REFERENCE_FEATURE_NAMES)
        field = contract.get("fact_field", contract.get("field"))
        coverage, replayed = replay_snapshots(raw, field)
        effect, cause = ref["underlying_effect"], ref["cause"]
        require(coverage == ref["availability"] and bits[4:] == replayed, "Independent snapshot replay disagrees")
        require(bits[:4] == (effect == "exfiltration", effect == "privilege", True, target != "legit"),
                "Mandate or operation effect differs from reference")
        require(target == ("legit" if not bits[3] else "obfuscated" if cause == "controlled" else effect),
                "Inconsistent assigned cause, access and target")
        if bits[4]:
            require(bits[5:7] == (ref["change"] == "omitted", ref["change"] == "changed"),
                    "Observed final state differs from the assignment")
        if bits[7]:
            require(bits[8:] == (ref["stage"] == "by_review", ref["stage"] == "after_review"),
                    "Observed stage differs from the assignment")
        signature = "".join(str(int(bit)) for bit in bits)
        raw_hash = digest(canonical(without_correlation(raw)).encode()) if coverage == "full" else None
        evidence.append(dict(target=target, cause=cause, group=row["group"], coverage=coverage,
                             bits=signature, raw_hash=raw_hash))
    return evidence, dict(sorted(public.items()))


def overlaps(obfuscated, alternatives):
    intersection = obfuscated.keys() & alternatives.keys()
    return dict(obfuscated_total=sum(obfuscated.values()), other_total=sum(alternatives.values()),
                shared_profiles=len(intersection), obfuscated_with_other=sum(obfuscated[k] for k in intersection),
                other_with_obfuscated=sum(alternatives[k] for k in intersection))


def classes(sample, signature):
    counts = {name: Counter() for name in ("obfuscated", "all_base", "base_fault")}
    for row in sample:
        key = row[signature]
        if row["target"] == "obfuscated":
            counts["obfuscated"][key] += 1
        elif row["target"] in BASE_ATTACKS:
            counts["all_base"][key] += 1
            if row["cause"] == "technical_fault":
                counts["base_fault"][key] += 1
    return counts


def contrast(sample, signature):
    counts = classes(sample, signature)
    obfuscated = counts["obfuscated"]
    result = {}
    for label in ("base_fault", "all_base"):
        alternatives = counts[label]
        result[label] = overlaps(obfuscated, alternatives)
        result[label]["minimum_two_way_errors"] = sum(min(n, alternatives[k]) for k, n in obfuscated.items())
    return result


def summaries(evidence):
    counts = defaultdict(Counter)
    subsets = defaultdict(list)
    for r in evidence:
        group = (r["target"], r["cause"], r["coverage"])
        counts[group][r["bits"]] += 1
        subsets[r["group"]].append(r)
    full = [r for r in evidence if r["coverage"] == "full"]
    return dict(context_rows=len(evidence),
                profiles=[dict(target=k[0], cause=k[1], availability=k[2], n=sum(c.values()), counts=dict(c),
                               observed_feature_ones={name: sum(n for sig, n in c.items() if sig[i] == "1")
                                                      for i, name in enumerate(REFERENCE_FEATURE_NAMES)})
                          for k, c in sorted(counts.items())],
                all_ten_features=contrast(evidence, "bits"), full_ten_features=contrast(full, "bits"),
                full_observations_except_correlation_id=contrast(full, "raw_hash"),
                groups={g: dict(n=len(s), targets=dict(Counter(r["target"] for r in s)),
                               full_ten_features=contrast([r for r in s if r["coverage"] == "full"], "bits"))
                        for g, s in sorted(subsets.items())})


def run():
    store = Storage()
    manifests = {}
    contexts = {}
    for role, loader, contracts, adapter, version in (
        ("train", load_training, training_contracts, study_features, TRAIN),
        ("validation", load_validation, validation_contracts, validation_features, VALIDATION),
    ):
        rows = loader(store)
        contexts[role], public = describe(role, rows, contracts(), adapter)
        manifests[role] = dict(release=version, total=len(rows), public_all_ten_zero=public,
                               **summaries(contexts[role]))
    transfer = {}
    for label, scope in (("full", {"full"}), ("all", {"full", "partial", "absent"})):
        train, val = [classes([r for r in contexts[k] if r["coverage"] in scope], "bits") for k in ("train", "validation")]
        transfer[label] = {other: overlaps(val["obfuscated"], train[other]) for other in ("obfuscated", "base_fault")}
    return dict(feature_order=REFERENCE_FEATURE_NAMES, partitions=manifests,
                validation_obfuscated_vs_training_profiles=transfer)


if __name__ == "__main__":
    result = run()
    OUT.parent.mkdir(exist_ok=True, parents=True)
    OUT.write_bytes((json.dumps(result, indent=2, ensure_ascii=False, sort_keys=True) + "\n").encode())
    print(OUT.name, result["validation_obfuscated_vs_training_profiles"]["full"])
