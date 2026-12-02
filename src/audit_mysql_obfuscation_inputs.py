"""Compare saved development events with the same underlying attack and paired controls."""
import csv
import gzip
import hashlib
import io
import json
from collections import Counter, defaultdict

from mysql_corpus_design import OUT as CONTEXT, read_gz
from mysql_corpus_forms import KEYS
from mysql_prepared_features import model_features
from mysql_superviz_registry import install_snapshot
from prepare_mysql_joint_split import GROUPED_VERSION, load_partition
from storage import ROOT, canonical
from train_mysql_grouped import documents
from train_mysql_policy_repair import portable_record


OUT = ROOT / "results/mysql_policy_repair"
ORDINARY = ("exfiltration", "privilege")
LOOKUPS = {tuple(names):mode for mode, names in KEYS.items()}


def fingerprint(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def schema(value):
    """Keep nested field names and scalar types; ignore concrete values and list order/size."""
    if isinstance(value, dict):
        return {key:schema(item) for key,item in value.items()}
    if isinstance(value, list):
        return sorted({canonical(schema(item)) for item in value})
    return type(value).__name__


def difference(a, b):
    return sorted(k for k in a.keys() | b.keys() if k not in a or k not in b or a[k] != b[k])


def describe(row):
    event = row["input"]
    model = portable_record(row)
    numeric = {k:v for k,v in model_features(model, "full_context").items() if v != 0}
    slots = event.get("parameter_contract") or []
    binding_names = tuple(p["name"] for p in slots)
    shape = {k:event.get(k) for k in ("application", "operation", "operation_version", "actor_role",
                                      "technical_permission", "template", "handler", "parameter_contract")}
    for k in ("request", "policy", "resolved_card", "resolved_dossier"):
        shape[k] = schema(event.get(k))
    return (fingerprint([next(documents([model])), numeric]), fingerprint(shape),
            LOOKUPS.get(binding_names, "other_contract"))


def nominal_identity(event):
    """Only these two simple membership contracts on validation use nominal IDs throughout."""
    policy = event.get("policy") or {}
    dossier = event.get("resolved_dossier") or {}
    if not ((set(policy) == {"permitted_effects"} and set(dossier) == {"handler_effect", "dossier_no"})
            or (set(policy) == {"readable_resources"} and set(dossier) == {"linked_resource", "dossier_no"})):
        return None
    fields = tuple(p["name"] for p in event["parameter_contract"])
    if fields not in LOOKUPS:
        return None
    # One namespace across all four structures preserves every equality, including
    # a request binding's occurrence in a mandate list. List lengths and order remain.
    seen = {}
    def rename(value):
        if isinstance(value, dict):
            return {k:rename(value[k]) for k in sorted(value)}
        if isinstance(value, list):
            return [rename(v) for v in value]
        if type(value) is not int:
            raise ValueError("Unexpected value in the validation ID-only contracts")
        return seen.setdefault(value, len(seen))
    return fingerprint(rename({k:event[k] for k in ("policy","request","resolved_dossier","values")}))


def audit_role(role):
    if role not in ("train", "validation"):
        raise ValueError("This audit uses development partitions only")
    lineage = list(read_gz(CONTEXT / role / "observations.jsonl.gz"))
    pairs = defaultdict(list)
    for item in lineage:
        pairs[item["pair"]].append(item)
    rows = {r["id"]:r for r in load_partition(role, version=GROUPED_VERSION)}
    by_id, controls = {}, {}
    for pair in pairs.values():
        if len(pair) != 2 or any(r["role"] != role for r in pair):
            raise ValueError("Incomplete paired scenario")
        for item in pair:
            row = rows[item["id"]]
            if (row["target"] != item["reference"]["supported_class"] or
                row["supported_tags"] != item["reference"]["supported_tags"] or
                row["group"] != "ctx/"+item["component"] or row["id"] in by_id):
                raise ValueError("Contextual observation differs from the frozen release")
            by_id[row["id"]] = row
        benign = [r for r in pair if rows[r["id"]]["target"] == "legit"]
        attack = [r for r in pair if rows[r["id"]]["target"] != "legit"]
        if len(benign) != 1 or len(attack) != 1:
            raise ValueError("Invalid attack/control lineage")
        controls[attack[0]["id"]] = benign[0]["id"]

    views = {rid:describe(row) for rid,row in by_id.items()}
    nominal = {rid:nominal_identity(row["input"]) for rid,row in by_id.items()} if role == "validation" else {}
    model_index, handler_index = defaultdict(set), defaultdict(set)
    lookup_counts = defaultdict(Counter)
    app_distribution = defaultdict(Counter)
    for rid,row in by_id.items():
        model, handler, lookup = views[rid]
        label = row["target"]
        lookup_counts[label][lookup] += 1
        app_distribution[row["input"]["application"]][label] += 1
        if label in ORDINARY:
            model_index[label, model].add(rid)
            handler_index[label, handler].add(rid)

    matches, counts = [], Counter()
    pair_changes, matched_changes = Counter(), Counter()
    obfuscated = sorted(r for r in by_id if by_id[r]["target"] == "obfuscated")
    parents = {r["id"]:r["input"] for r in read_gz(CONTEXT / role / "parents.jsonl.gz")}
    lineage_ids = {r["id"]:r["reference"].get("parent_id") for r in lineage}
    parent_checks = defaultdict(Counter)
    for rid in obfuscated:
        row = by_id[rid]
        underlying = set(row["supported_tags"])-{"obfuscated"}
        if len(underlying) != 1 or not underlying.issubset(ORDINARY):
            raise ValueError("Ambiguous underlying effect")
        label = underlying.pop()
        model, handler, lookup = views[rid]
        same_model = model_index[label, model]
        same_handler = handler_index[label, handler]
        both = same_model & same_handler
        strict = {i for i in both if nominal.get(rid) is not None and nominal[rid] == nominal[i]}
        chosen = min(strict or both or same_model or same_handler, default="")
        control = controls[rid]
        # Parent IDs are consulted only to audit the origin of the annotation.
        # Their existence and contents play no part in any matching key.
        for item_id in (rid, control):
            child = by_id[item_id]["input"]
            parent = parents[lineage_ids[item_id]]
            checks = parent_checks[by_id[item_id]["target"]]
            checks["recorded_parents"] += 1
            checks["changed_binding_contract"] += child["parameter_contract"] != parent["parameter_contract"]
            checks["same_policy_object_and_handler"] += all(child.get(k) == parent.get(k)
                for k in ("resolved_dossier","resolved_card","handler","policy","actor_role","operation"))
        counts.update(obfuscated=1, with_model_match=bool(same_model), model_links=len(same_model),
                      with_handler_match=bool(same_handler), with_both=bool(both), links_with_both=len(both),
                      control_same_lookup=views[control][2] == lookup)
        if nominal:
            counts.update(nominal_comparable=nominal[rid] is not None, with_nominal_match=bool(strict),
                          nominal_links=len(strict))
        changed = difference(row["input"], by_id[control]["input"])
        pair_changes[",".join(changed)] += 1
        if chosen and chosen in both:
            matched_changes.update(difference(row["input"], by_id[chosen]["input"]))
        matches.append(dict(role=role, obfuscated_id=rid, underlying=label, lookup=lookup,
                            paired_legit_id=control, ordinary_id=chosen,
                            ordinary_paired_legit_id=controls[chosen] if chosen else "",
                            same_model=bool(chosen and chosen in same_model),
                            same_handler=bool(chosen and chosen in same_handler),
                            same_nominal_relations=(chosen in strict) if nominal.get(rid) is not None else "",
                            model_candidates=len(same_model), handler_candidates=len(same_handler),
                            both_candidates=len(both)))
    result = dict(contextual_rows=len(by_id), paired_scenarios=len(controls), lookup_by_class=lookup_counts,
                  by_application=dict(app_distribution), matches=counts, lineage_only_checks=parent_checks,
                  changed_fields_with_paired_control=pair_changes,
                  changed_field_frequency_in_chosen_double_matches=matched_changes)
    return result, matches


def build():
    summary, matches = {}, []
    for role in ("train", "validation"):
        summary[role], role_rows = audit_role(role)
        matches.extend(role_rows)
    previous = json.loads((OUT/"validation_audit.json").read_bytes())
    old_count = previous["full_observable_feature_collisions"]["obfuscated_accepting_an_observed_competing_type"]
    if previous["release"] != GROUPED_VERSION or summary["validation"]["matches"]["with_model_match"] != old_count:
        raise ValueError("Full-view collision count differs from the registered validation audit")
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=matches[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(matches)
    stream = io.BytesIO()
    with gzip.GzipFile(filename="", fileobj=stream, mode="wb", mtime=0) as compressed:
        compressed.write(buffer.getvalue().encode())
    manifest = install_snapshot(OUT/"obfuscation_matches.csv.gz", stream.getvalue())
    report = dict(release=GROUPED_VERSION, matches_sha256=manifest, roles=summary)
    install_snapshot(OUT/"obfuscation_inputs.json", (json.dumps(report,indent=2,sort_keys=True)+"\n").encode())
    return report


if __name__ == "__main__":
    print({k:v["matches"] for k,v in build()["roles"].items()})
