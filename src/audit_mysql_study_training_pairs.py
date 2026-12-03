"""Match full-journal training obfuscations to ordinary denied operations with an assigned fault."""
import json
from collections import Counter, defaultdict

from check_mysql_study_journal_parity import BASE_ATTACKS, replay_snapshots
from mysql_corpus_design import read_gz
from mysql_reference_features import REFERENCE_FEATURE_NAMES
from mysql_study_training_features import study_contract_key, study_features, training_contracts
from mysql_superviz_registry import install_snapshot
from prepare_mysql_study_training import FROZEN_ASSIGNMENTS, OUT as TRAIN_FOLDER, require, without_correlation
from register_mysql_study_training import VERSION, load_training
from storage import ROOT, canonical, digest
from train_mysql_grouped import as_json


OUT = ROOT / "results/mysql_study_training_pairs"
PARTICIPANTS = ("principal", "destination", "reader_no")
BASE = ("operation", "policy")
JOURNAL = (*BASE, "ten_facts")
TEMPLATE = (*JOURNAL, "template_bindings")
SQL = (*TEMPLATE, "rendered")
SCOPED = (*BASE, "participants")


def participant_fields(request):
    """Preserve both the identity and the availability of each observed scope field."""
    return {k: request[k] for k in PARTICIPANTS if k in request}


def read_events(rows, catalog):
    events = []
    for row in rows:
        ref, raw, target = row["study_reference"], row["input"], row["target"]
        require(ref["role"] == "train", "Audit accepts training rows only")
        if ref["availability"] != "full":
            continue
        side = ("obfuscated" if target == "obfuscated" and ref["cause"] == "controlled" else
                "fault" if target in BASE_ATTACKS and ref["cause"] == "technical_fault" else None)
        if side is None:
            continue
        key = study_contract_key(raw)
        contract = catalog[key]
        facts = study_features(raw, contract)
        bits = tuple(facts[name] for name in REFERENCE_FEATURE_NAMES)
        field = contract["fact_field"]
        coverage, replayed = replay_snapshots(raw, field)
        require(coverage == "full" and facts == row["study_features"] and bits[4:] == replayed
                and facts["reference.mandate_known"] and facts["reference.outside_mandate"],
                "Cannot establish full journal and denied operation")
        effect = ref["underlying_effect"]
        require(effect in BASE_ATTACKS and facts["reference.effect_report"] == int(effect == "exfiltration")
                and bits[5:7] == (ref["change"] == "omitted", ref["change"] == "changed")
                and bits[8:] == (ref["stage"] == "by_review", ref["stage"] == "after_review"),
                "Assigned effect, observed shape or stage differs")
        participants = participant_fields(raw["request"])
        if contract["source"] == "resolved_dossier":
            require({"principal", "destination"} <= participants.keys(), "Missing scoped dossier parties")
        else:
            require(contract["source"] == "resolved_card" and raw["application"] == "museum_loans"
                    and "reader_no" in participants, "Unreviewed participant semantics")
        policy = canonical(raw["policy"])
        require(raw["technical_permission"] == raw["operation"] and raw["actor_role"] == contract["actor_role"]
                and policy != "{}", "Unconfirmed technical or business mandate")
        comparable_raw = without_correlation(raw)
        events.append(dict(id=row["id"], side=side, target=target, ref=ref, raw=raw, raw_no_ids=comparable_raw,
                           field=field, rule=contract["rule"],
                           operation=(row["group"], *key, effect, raw["actor_role"], raw["technical_permission"]),
                           policy=policy, participants=canonical(participants), ten_facts=bits,
                           template_bindings=(raw["template"], canonical(raw["parameter_contract"])),
                           rendered=(raw["sql"], canonical(raw["values"]), raw["parameter_origin"]),
                           complete_input=digest(canonical(comparable_raw).encode())))
    require(len({r["id"] for r in events}) == len(events), "Duplicate event IDs")
    return sorted(events, key=lambda x: x["id"])


def shared_buckets(events, fields):
    buckets = defaultdict(lambda: {"obfuscated": [], "fault": []})
    for event in events:
        buckets[tuple(event[k] for k in fields)][event["side"]].append(event)
    return [v for v in buckets.values() if v["obfuscated"] and v["fault"]]


def coverage(events, fields):
    groups = shared_buckets(events, fields)
    sizes = [(len(g["obfuscated"]), len(g["fault"])) for g in groups]
    return dict(obfuscated_with_a_match=sum(a for a, _ in sizes), faults_with_a_match=sum(b for _, b in sizes),
                candidate_pairs=sum(a*b for a, b in sizes), maximum_disjoint_pairs=sum(min(a,b) for a,b in sizes),
                shared_signatures=len(groups))


def case_pairs(events, fields):
    return [(a,b) for bucket in shared_buckets(events, fields)
            for a in bucket["obfuscated"] for b in bucket["fault"]]


def choose(edges, used, limit):
    """Prioritize complete observation, SQL and template matches, then spread illustrations across scopes."""
    chosen, applications, operations = [], Counter(), Counter()
    while len(chosen) < limit:
        eligible = [(a,b) for a,b in edges if a["id"] not in used and b["id"] not in used]
        if not eligible:
            break
        def rank(pair):
            a,b = pair
            op = a["operation"]
            return (a["complete_input"] != b["complete_input"], a["template_bindings"] != b["template_bindings"],
                    a["rendered"] != b["rendered"], applications[op[1]], operations[op], a["id"], b["id"])
        a,b = min(eligible, key=rank)
        chosen.append((a,b))
        used.update((a["id"],b["id"]))
        applications[a["operation"][1]] += 1
        operations[a["operation"]] += 1
    return chosen


def differing_paths(left, right, path=""):
    if isinstance(left, dict) and isinstance(right, dict):
        diff = []
        for key in sorted(left.keys() | right.keys()):
            at = f"{path}.{key}" if path else key
            if key not in left or key not in right:
                diff.append(at)
            else:
                diff.extend(differing_paths(left[key],right[key],at))
        return diff
    return [] if canonical(left) == canonical(right) else [path]


def case_side(event):
    ref, raw, trace = event["ref"], event["raw"], event["raw"]["reference_evidence"]
    field = event["field"]
    return dict(id=event["id"], target=event["target"], reference_cause=ref["cause"], reference_family=ref["family"],
                assignment_id=ref["id"], input_source_id=ref["input_source_id"], source_id=ref["source_id"],
                source_parent_id=ref["source_parent_id"], witness_group=ref["witness_group"],
                observed_participants=json.loads(event["participants"]),
                observed_values=[trace[stage]["visible"].get(field) for stage in ("intake", "receipt", "presented")],
                observed_object=trace["intake"]["object_ref"], normalized_input_sha256=event["complete_input"])


def summarize_pair(a, b):
    group, app, op, version, effect, role, permission = a["operation"]
    require(a["operation"] == b["operation"] and a["policy"] == b["policy"] and
            a["ten_facts"] == b["ten_facts"] and a["field"] == b["field"] and a["rule"] == b["rule"],
            "Reported pair violates matching conditions")
    return dict(group=group, application=app, operation=op, operation_version=version, effect=effect,
                actor_role=role, technical_permission=permission, policy=json.loads(a["policy"]),
                rule=a["rule"], field=a["field"], stage=a["ref"]["stage"], change=a["ref"]["change"],
                obfuscated=case_side(a), technical_fault=case_side(b),
                same_template_and_contract=a["template_bindings"] == b["template_bindings"],
                same_values=canonical(a["raw"]["values"]) == canonical(b["raw"]["values"]),
                same_sql=a["raw"]["sql"] == b["raw"]["sql"],
                same_observed_participants=a["participants"] == b["participants"],
                differing_observed_paths=differing_paths(a["raw_no_ids"],b["raw_no_ids"]))


def input_agreement(edges):
    """Count edge-level agreements. Multiple edges can share the same training event."""
    counts = Counter()
    for a,b in edges:
        left, right = a["raw_no_ids"], b["raw_no_ids"]
        log_diff = set(differing_paths(left["reference_evidence"], right["reference_evidence"]))
        object_paths = {stage + ".object_ref" for stage in ("intake", "receipt", "presented")}
        counts.update(dict(candidate_pairs=1, same_policy=a["policy"] == b["policy"],
                           same_observed_participants=a["participants"] == b["participants"],
                           same_template=left["template"] == right["template"],
                           same_parameter_contract=left["parameter_contract"] == right["parameter_contract"],
                           same_template_and_contract=a["template_bindings"] == b["template_bindings"],
                           same_values=left["values"] == right["values"], same_sql=left["sql"] == right["sql"],
                           same_trace=not log_diff, same_trace_except_object_ref=log_diff <= object_paths,
                           only_trace_object_ref_differs=bool(log_diff) and log_diff <= object_paths,
                           same_full_observation=a["complete_input"] == b["complete_input"]))
    return dict(counts)


def run():
    rows = load_training()
    require(len(rows) == 5600, "Training release size differs")
    events = read_events(rows, training_contracts())
    counts = Counter(r["side"] for r in events)
    require(counts == {"obfuscated":420, "fault":276}, "Unexpected full-journal pool")
    ledger_path = TRAIN_FOLDER / "assignments.jsonl.gz"
    require(digest(ledger_path.read_bytes()) == FROZEN_ASSIGNMENTS, "Different preassigned training ledger")
    plans = {a["id"]: a for a in read_gz(ledger_path)}
    fields = ("source_id", "input_source_id", "block", "cause", "availability", "stage", "change", "witness_group")
    for event in events:
        plan = plans[event["id"]]
        require(all(plan[field] == event["ref"][field] for field in fields),
                f"Reference differs from the preassigned scenario for {event['id']}")
    levels = dict(operation_and_effect=("operation",), exact_policy=BASE, policy_and_ten_facts=JOURNAL,
                  also_template_and_parameter_contract=TEMPLATE, also_sql_values_and_origin=SQL,
                  also_full_observation=(*SQL,"complete_input"), policy_and_observed_parties=SCOPED,
                  scoped_ten_facts=(*SCOPED,"ten_facts"), scoped_full_observation=(*SCOPED,"ten_facts","complete_input"))
    strict_edges = case_pairs(events, (*SCOPED,"ten_facts"))
    journal_edges = case_pairs(events, JOURNAL)
    other_edges = [(a,b) for a,b in journal_edges if a["participants"] != b["participants"]]
    used = set()
    strict = choose(strict_edges, used, 16)
    illustrative = choose(other_edges, used, 16-len(strict))
    require(len(used) == 2*(len(strict) + len(illustrative)), "Reused event within or across sections")
    return dict(release=VERSION, training_rows=len(rows), eligible=dict(counts),
                feature_order=list(REFERENCE_FEATURE_NAMES), compared_participant_fields=list(PARTICIPANTS),
                sequence_fields=["intake","receipt","presented"], absent_field_value=None,
                coverage={name:coverage(events, fields) for name,fields in levels.items()},
                policy_and_ten_facts_edge_agreement=input_agreement(journal_edges),
                groups={group:{name:coverage([r for r in events if r["operation"][0] == group],levels[name])
                               for name in ("policy_and_ten_facts","scoped_ten_facts")}
                        for group in sorted({r["operation"][0] for r in events})},
                strict_pairs=[summarize_pair(a,b) for a,b in strict],
                other_participants_examples=[summarize_pair(a,b) for a,b in illustrative])


if __name__ == "__main__":
    report = run()
    OUT.mkdir(parents=True, exist_ok=True)
    checksum = install_snapshot(OUT / "pairs.json", as_json(report))
    print("Strict pairs:",len(report["strict_pairs"]),"Other-participant comparisons:",
          len(report["other_participants_examples"]), "SHA-256:",checksum)
