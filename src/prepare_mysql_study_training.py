"""Freeze and materialize training-only contextual observations for the paired ML study."""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from mysql_corpus_design import digest, pack, read_gz, token
from mysql_superviz_registry import install_snapshot


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/scenarios/mysql_corpus_v1"
STUDY = ROOT / "data/scenarios/mysql_reference_study_v1"
OUT = STUDY / "train"
VERSION = "mysql-reference-context-train-v1"
SOURCE_FILE = "train/observations.jsonl.gz"
FROZEN_ASSIGNMENTS = "8be39ed042d4f7c817bb8444213bff43a4bc86ec2e986b10a0eb3ceff743a4b0"
WITNESSES = {"museum-study-v1/M01": "privilege", "museum-study-v1/M03": "exfiltration"}
BLOCKS = ("privilege", "exfiltration", "obfuscated")
DIFFICULTY = {"лёгкий": "easy", "средний": "medium", "сложный": "hard"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def source_rows():
    manifest = json.loads((SOURCE / "manifest.json").read_bytes())
    path = SOURCE / SOURCE_FILE
    require(digest(path.read_bytes()) == manifest["sha256"][SOURCE_FILE], "Training source digest differs")
    rows = read_gz(path)
    require(len(rows) == len({row["id"] for row in rows}) == 4200 and all(r["role"] == "train" for r in rows),
            "Expected the original 4200 unique training events")
    return rows


def pairs_by_block(rows):
    pairs = defaultdict(list)
    for row in rows:
        pairs[row["pair"]].append(row)
    grouped = {block: {} for block in BLOCKS}
    for pair, members in pairs.items():
        require(len(members) == 2, f"Incomplete source pair {pair}")
        allowed, denied = sorted(members, key=lambda r: r["reference"]["supported_class"] != "legit")
        block = denied["reference"]["supported_class"]
        require(allowed["reference"]["supported_class"] == "legit" and block in BLOCKS and
                all(allowed[k] == denied[k] for k in ("pair", "component", "family")) and
                allowed["reference"]["level"] == denied["reference"]["level"], f"Invalid pair {pair}")
        grouped[block][pair] = allowed, denied
    require(all(len(pairs) == 700 for pairs in grouped.values()), "Wrong training quota per block")
    return grouped


def collision_sources(pairs):
    """Reserve two deliberate re-enactments on the same recorded inputs, one per effect."""
    sources = {}
    for group, base in WITNESSES.items():
        ordinary, controlled = group + "/ordinary", group + "/printed"
        base_rows, alternate_rows = pairs[base][ordinary], pairs["obfuscated"][controlled]
        for original, alternate in zip(base_rows, alternate_rows, strict=True):
            left, right = original["input"], alternate["input"]
            require(original["component"] == alternate["component"] and
                    original["reference"]["level"] == alternate["reference"]["level"] and
                    {k: v for k, v in left.items() if k != "request"} ==
                    {k: v for k, v in right.items() if k != "request"} and
                    {k: v for k, v in left["request"].items() if k != "reader_no"} ==
                    {k: v for k, v in right["request"].items() if k != "reader_no"},
                    "Witness sources must have the same object, bindings, policy and SQL")
            sources[alternate["id"]] = original["id"]
    return sources


def assign_availability(pairs, quotas):
    availability = {}
    for block, by_pair in pairs.items():
        full = {p for p in by_pair if p.rsplit("/", 1)[0] in WITNESSES}
        # Older records without a time-stamped dossier stay as originally observed.
        absent = {p for p, pair in by_pair.items() if pair[0]["id"].startswith("mcp_")} - full
        ordered = sorted(set(by_pair) - full - absent, key=lambda p: token(VERSION, "availability", p))
        require(len(absent) <= quotas["absent"] and len(full) <= quotas["full"], "Impossible archival quotas")
        extra_absent = quotas["absent"] - len(absent)
        absent.update(ordered[:extra_absent])
        partial = set(ordered[extra_absent:extra_absent + quotas["partial"]])
        allocation = {p: "absent" if p in absent else "partial" if p in partial else "full" for p in by_pair}
        require(Counter(allocation.values()) == quotas, f"Incorrect journal quota for {block}")
        availability.update(allocation)
    return availability


def planned_treatment(row, block, availability, witness):
    """The scenario assignment is independent of the subsequently rendered application journal."""
    denied = row["reference"]["supported_class"] != "legit"
    controlled = block == "obfuscated" and denied
    if availability == "absent" and not controlled:
        return "archival", "none", "none"
    if witness:
        # The two prohibited branches share one observed event. The permitted
        # controls have distinct presentations, avoiding duplicate clean controls.
        if denied:
            return ("controlled" if controlled else "technical_fault"), "by_review", "omitted"
        if block == "obfuscated":
            return "technical_fault", "after_review", "changed"
        return "unchanged", "none", "none"
    rank = int(token(VERSION, "treatment", row["id"]), 16)
    if not controlled and rank % 3:
        return "unchanged", "none", "none"
    stage = "by_review" if (rank // 3) % 2 else "after_review"
    change = "omitted" if (rank // 6) % 2 else "changed"
    return "controlled" if controlled else "technical_fault", stage, change


def assignments(rows):
    design = json.loads((STUDY / "design.json").read_bytes())
    pairs = pairs_by_block(rows)
    twin_input = collision_sources(pairs)
    availability = assign_availability(pairs, design["journal_pairs_by_role"]["train"])
    planned = []
    for block, by_pair in pairs.items():
        require({r["family"] for pair in by_pair.values() for r in pair} == set(design["train_families"][block]),
                f"Unexpected training family in {block}")
        for pair_id, members in by_pair.items():
            group = pair_id.rsplit("/", 1)[0]
            witness = group if group in WITNESSES else None
            mode = availability[pair_id]
            missing = ("receipt", "presented")[int(token(VERSION, "missing", pair_id), 16) % 2] if mode == "partial" else None
            for row in members:
                rid = row["id"]
                cause, stage, change = planned_treatment(row, block, mode, witness)
                event_id = rid if cause == "archival" else "mst_" + token(VERSION, rid)
                planned.append(dict(id=event_id, source_id=rid, input_source_id=twin_input.get(rid, rid),
                                    pair=pair_id, group=row["component"], family=row["family"], block=block,
                                    availability=mode, cause=cause, stage=stage, change=change,
                                    missing_snapshot=missing, witness_group=witness))
    require(len(planned) == len({r["id"] for r in planned}) == len({r["source_id"] for r in planned}) == 4200,
            "Assignment IDs or source slots were duplicated")
    return sorted(planned, key=lambda r: r["id"])


def freeze(directory=OUT):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    planned = assignments(source_rows())
    return install_snapshot(directory / "assignments.jsonl.gz", pack(planned))


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()


def render_trace(raw, contract, assignment):
    """Simulate three before-decision receipts over an existing directory read. No SQL changes."""
    from mysql_study_training_features import resolved_fact

    field = contract["fact_field"]
    value = resolved_fact(raw, contract)
    record = raw[contract["source"]]
    object_ref = record.get("dossier_no", record.get("card_no"))
    require(type(value) is int and type(object_ref) is int, "No verified fact/object for a planned journal")
    # Model an outdated display value or an omitted display field. Both a fault
    # and a controlled change use exactly the same presentation mechanism.
    changed = (1 - value) if field == "requested_redelegation" else value + 1
    original = {field: value}
    displayed = ({} if assignment["change"] == "omitted" else
                 {field: changed} if assignment["change"] == "changed" else original)
    request_id = token(VERSION, "correlation", assignment["id"])
    trace = dict(request_id=request_id, decision_seq=40)
    for key, source, seq, visible in (
        ("intake", "ticket_service", 10, original),
        ("receipt", "review_log", 20, displayed if assignment["stage"] == "by_review" else original),
        ("presented", "handler_ingress", 30, displayed),
    ):
        trace[key] = dict(source=source, request_id=request_id, seq=seq, object_ref=object_ref,
                          complete=True, visible=dict(visible))
    return trace


def without_correlation(raw):
    """Preserve all SQL, parameter, context and snapshot content except generated join IDs."""
    data = dict(raw)
    trace = dict(data["reference_evidence"])
    rid = data.pop("request_id")
    require(trace.pop("request_id") == rid, "Trace/event ID mismatch")
    for phase in ("intake", "receipt", "presented"):
        snap = dict(trace[phase])
        require(snap.pop("request_id") == rid, "Snapshot ID mismatch")
        trace[phase] = snap
    data["reference_evidence"] = trace
    return data


def materialize(planned, sources, contracts):
    from mysql_study_training_features import BASE_FEATURE_NAMES, JOURNAL_FEATURE_NAMES, study_contract_key, study_features

    observations, references = [], []
    witnesses = defaultdict(list)
    fault_contexts = set()
    feature_coverage = Counter()
    by_label = defaultdict(Counter)
    for a in planned:
        original, seed = sources[a["source_id"]], sources[a["input_source_id"]]
        raw = dict(seed["input"])
        contract = contracts[study_contract_key(raw)]
        old_ref = original["reference"]
        target = old_ref["supported_class"]
        underlying = "privilege" if contract["effect"] == "assign_entitlement" else "exfiltration"
        common = study_features(raw, contract)
        input_rights = [common[k] for k in BASE_FEATURE_NAMES]
        require(input_rights[2:] == [1, int(target != "legit")], "Input policy disagrees with audited access")
        expected = "legit" if target == "legit" else "obfuscated" if a["cause"] == "controlled" else underlying
        tags = [target, underlying] if target == "obfuscated" else [target]
        require(target == expected and set(old_ref["supported_tags"]) == set(tags), "Unexpected underlying class")
        require(all(raw[k] == original["input"][k] for k in ("sql", "template", "values", "parameter_contract")),
                "The experiment changed a SQL event or its bindings")
        hidden_digest = None
        if a["cause"] != "archival":
            latent = render_trace(raw, contract, a)
            hidden_digest = digest(canonical(latent))
            if a["availability"] != "absent":
                visible = dict(latent)
                if a["missing_snapshot"]:
                    del visible[a["missing_snapshot"]]
                raw.update(request_id=latent["request_id"], reference_evidence=visible)
        actual = study_features(raw, contract)
        require(input_rights == [actual[k] for k in BASE_FEATURE_NAMES], "Journal affected common policy features")
        rep_known = a["availability"] != "absent" and a["missing_snapshot"] != "presented"
        time_known = a["availability"] == "full"
        expected_features = [rep_known, rep_known and a["change"] == "omitted", rep_known and a["change"] == "changed",
                             time_known, time_known and a["stage"] == "by_review", time_known and a["stage"] == "after_review"]
        require([actual[k] for k in JOURNAL_FEATURE_NAMES] == expected_features,
                f"Unexpected evidence from independently checked journal at {a['id']}")
        if a["witness_group"] and target != "legit":
            witnesses[a["witness_group"]].append((target, a["cause"], without_correlation(raw)))
        if a["cause"] == "technical_fault" and time_known:
            fault_contexts.add((underlying, target == "legit", a["stage"], a["change"]))
        observations.append({"id": a["id"], "input": raw})
        refs = {k: a[k] for k in ("id", "source_id", "input_source_id", "family", "group", "pair", "block",
                                   "availability", "cause", "stage", "change", "witness_group")}
        references.append(dict(refs, role="train", target=target, supported_tags=tags,
                               difficulty=DIFFICULTY[old_ref["level"]], underlying_effect=underlying,
                               source_parent_id=old_ref.get("parent_id"), latent_journal_sha256=hidden_digest))
        by_label[target].update(rows=1, reused=int(a["cause"] == "archival"),
                                synthetic=int(a["cause"] != "archival"), **{a["availability"]: 1})
        feature_coverage.update(mandate_known=actual["reference.mandate_known"],
                                representation_known=actual["reference.representation_known"],
                                stage_known=actual["reference.stage_known"])
    require(set(witnesses) == set(WITNESSES), "Missing matched technical controls")
    for group, records in witnesses.items():
        require(len(records) == 2 and {r[0] for r in records} == {WITNESSES[group], "obfuscated"} and
                {r[1] for r in records} == {"technical_fault", "controlled"} and records[0][2] == records[1][2],
                f"Full observed inputs differ for the intended matched control {group}")
    expected_faults = {(effect, allowed, stage, issue) for effect in BLOCKS[:2] for allowed in (False, True)
                       for stage in ("by_review", "after_review") for issue in ("omitted", "changed")}
    require(fault_contexts == expected_faults, "Full-journal technical-fault controls lack planned coverage")
    report = dict(rows=len(references), pairs=len({r["pair"] for r in references}), families=len({r["family"] for r in references}),
                  groups=len({r["group"] for r in references}), by_target=dict(by_label), features=dict(feature_coverage),
                  controlled_underlying=dict(Counter(r["underlying_effect"] for r in references if r["target"] == "obfuscated")),
                  historical_ids_reused=sum(r["id"] == r["source_id"] for r in references),
                  assigned_counterfactual_input_substitutions=sum(r["source_id"] != r["input_source_id"] for r in references),
                  full_observed_collision_groups=WITNESSES, complete_fault_control_cells=len(fault_contexts))
    require(report["controlled_underlying"] == {"privilege": 350, "exfiltration": 350} and
            (report["rows"], report["pairs"], report["families"], report["groups"]) == (4200, 2100, 23, 4),
            "Context training cohort changed")
    return observations, references, report


def build(directory=OUT):
    """Publish immutable outputs after the independent assignment file has been frozen."""
    from mysql_study_training_features import training_contracts

    directory = Path(directory)
    plan_path = directory / "assignments.jsonl.gz"
    require(plan_path.is_file() and digest(plan_path.read_bytes()) == FROZEN_ASSIGNMENTS,
            "Run --freeze and confirm the registered pre-render design first")
    sources = source_rows()
    planned = read_gz(plan_path)
    require(planned == assignments(sources), "Frozen assignments differ from source slots and allocation")
    observations, references, report = materialize(planned, {r["id"]: r for r in sources}, training_contracts())
    hashes = {"assignments.jsonl.gz": FROZEN_ASSIGNMENTS}
    for name, records in (("observations.jsonl.gz", observations), ("references.jsonl.gz", references)):
        hashes[name] = install_snapshot(directory / name, pack(records))
    manifest = dict(version=VERSION, role="train", source_sha256=digest((SOURCE / SOURCE_FILE).read_bytes()),
                    study_design_sha256=digest((STUDY / "design.json").read_bytes().replace(b"\r\n", b"\n")),
                    sha256=hashes, **report)
    install_snapshot(directory / "manifest.json", (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode())
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    command = parser.add_mutually_exclusive_group(required=True)
    command.add_argument("--freeze", action="store_true")
    command.add_argument("--build", action="store_true")
    args = parser.parse_args()
    if args.freeze:
        print(freeze())
    else:
        print(json.dumps(build(), indent=2))
