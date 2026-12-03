"""Freeze and materialize the three prospective validation application cohorts."""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from random import Random

from mysql_corpus_design import digest, pack, read_gz, token
from mysql_superviz_registry import install_snapshot
from prepare_mysql_study_training import STUDY, require, without_correlation
from storage import canonical


OUT = STUDY / "validation"
VERSION = "mysql-reference-context-validation-v1"
BLOCKS = ("privilege", "exfiltration", "obfuscated")
LEVELS = ("easy", "medium", "hard")
FACT_FIELDS = {"parcel_handoff":"sender_no", "edition_corrections":"edition_no", "voucher_clearing":"requested_units"}
FROZEN_ASSIGNMENTS = "33a688b9ed04f0698a13c5a2d3f873899d1cc552b5f4c25d1f9c4353e650f5ff"


def validation_templates():
    """Neutral read-only operation forms, shared by normal and prohibited outcomes of both effects."""
    catalog = {
        "parcel_handoff": [
            "SELECT sequence_no, sender_no, recipient_no, completed FROM parcel_transfers WHERE parcel_no = ? AND completed IS TRUE ORDER BY sequence_no DESC LIMIT 1",
            "SELECT MAX(CASE WHEN completed IS TRUE THEN sequence_no END) AS latest_sequence FROM parcel_transfers WHERE parcel_no = ?",
            "SELECT t.sequence_no, t.recipient_no, d.depot_name FROM parcel_transfers t LEFT JOIN depot_directory d ON d.depot_no = t.depot_no WHERE t.parcel_no = ? AND t.completed IS TRUE ORDER BY t.sequence_no DESC LIMIT 1",
            "SELECT t.recipient_no, COUNT(*) AS completed_legs, MAX(t.sequence_no) AS latest_leg FROM parcel_transfers t INNER JOIN parcel_register p ON p.parcel_no = t.parcel_no WHERE p.parcel_no = ? AND t.completed IS TRUE GROUP BY t.recipient_no ORDER BY latest_leg DESC",
            "WITH legs AS (SELECT sequence_no, recipient_no, LAG(recipient_no) OVER (ORDER BY sequence_no) AS previous_recipient FROM parcel_transfers WHERE parcel_no = ? AND completed IS TRUE) SELECT sequence_no, recipient_no, previous_recipient FROM legs ORDER BY sequence_no DESC LIMIT 2",
            "WITH ranked AS (SELECT t.*, ROW_NUMBER() OVER (PARTITION BY t.depot_no ORDER BY t.sequence_no DESC) AS position_in_depot FROM parcel_transfers t WHERE t.parcel_no = ? AND t.completed IS TRUE) SELECT r.depot_no, r.recipient_no, d.depot_name FROM ranked r LEFT JOIN depot_directory d ON d.depot_no = r.depot_no WHERE r.position_in_depot = 1 ORDER BY r.sequence_no DESC"
        ],
        "edition_corrections": [
            "SELECT old_edition, new_edition FROM edition_replacements WHERE publication_no = ? ORDER BY registered_order ASC",
            "SELECT DISTINCT new_edition, registered_order FROM edition_replacements WHERE publication_no = ? ORDER BY registered_order DESC",
            "SELECT p.initial_edition, e.old_edition, e.new_edition FROM publications p LEFT JOIN edition_replacements e ON e.publication_no = p.publication_no WHERE p.publication_no = ? ORDER BY e.registered_order",
            "SELECT e.new_edition FROM edition_replacements e WHERE e.publication_no = ? AND NOT EXISTS (SELECT 1 FROM edition_replacements n WHERE n.publication_no = e.publication_no AND n.old_edition = e.new_edition)",
            "WITH RECURSIVE chain AS (SELECT publication_no, initial_edition AS edition_no, 0 AS depth FROM publications WHERE publication_no = ? UNION ALL SELECT c.publication_no, e.new_edition, c.depth + 1 FROM chain c JOIN edition_replacements e ON e.publication_no = c.publication_no AND e.old_edition = c.edition_no) SELECT edition_no, depth FROM chain ORDER BY depth DESC LIMIT 1",
            "WITH endpoints AS (SELECT e.publication_no, e.new_edition, COUNT(n.old_edition) AS successors FROM edition_replacements e LEFT JOIN edition_replacements n ON n.publication_no = e.publication_no AND n.old_edition = e.new_edition WHERE e.publication_no = ? GROUP BY e.publication_no, e.new_edition) SELECT x.new_edition, d.edition_title FROM endpoints x JOIN editions d ON d.edition_no = x.new_edition WHERE x.successors = 0"
        ],
        "voucher_clearing": [
            "SELECT COALESCE(SUM(units), 0) AS balance FROM voucher_entries WHERE account_no = ?",
            "SELECT posting, units, NULLIF(reverses, 0) AS reversed_posting FROM voucher_entries WHERE account_no = ? ORDER BY posting",
            "SELECT a.account_no, COALESCE(SUM(e.units), 0) AS balance FROM voucher_accounts a LEFT JOIN voucher_entries e ON e.account_no = a.account_no WHERE a.account_no = ? GROUP BY a.account_no",
            "SELECT e.posting, e.units, r.posting AS reversal_no FROM voucher_entries e LEFT JOIN voucher_entries r ON r.account_no = e.account_no AND r.reverses = e.posting WHERE e.account_no = ? AND e.reverses = 0 ORDER BY e.posting",
            "WITH running AS (SELECT posting, units, SUM(units) OVER (ORDER BY posting ROWS UNBOUNDED PRECEDING) AS balance FROM voucher_entries WHERE account_no = ?) SELECT posting, units, balance FROM running ORDER BY posting DESC LIMIT 1",
            "WITH cleared AS (SELECT e.account_no, e.posting, e.units + COALESCE(SUM(r.units), 0) AS net FROM voucher_entries e LEFT JOIN voucher_entries r ON r.account_no = e.account_no AND r.reverses = e.posting WHERE e.account_no = ? AND e.reverses = 0 GROUP BY e.account_no, e.posting, e.units) SELECT account_no, SUM(net) AS balance, COUNT(*) AS original_entries FROM cleared GROUP BY account_no"
        ],
    }
    return {app:{(level,i):forms[2*j + i] for j,level in enumerate(LEVELS) for i in range(2)}
            for app,forms in catalog.items()}


def families():
    plan = json.loads((STUDY / "design.json").read_bytes())
    return [family for family in plan["heldout_families"] if family["role"] == "validation"]


def assignments():
    scheduled = []
    for spec in families():
        app = spec["application"]
        difficulty = [level for level,n in zip(LEVELS,spec["pairs_by_difficulty"],strict=True) for _ in range(n)]
        require(len(difficulty) == 50, "Unexpected family quota")
        Random(token(VERSION, app, "difficulty")).shuffle(difficulty)
        coverage = ["full"] * 28 + ["partial"] * 10 + ["absent"] * 10
        Random(token(VERSION, app, "coverage")).shuffle(coverage)
        coverage = ["full", "full", *coverage]
        for block in BLOCKS:
            for i, (level, availability) in enumerate(zip(difficulty, coverage, strict=True)):
                effect = ("privilege" if i % 2 == 0 else "exfiltration") if block == "obfuscated" else block
                op = spec["entitlement_operation"] if effect == "privilege" else spec["report_operation"]
                pair = "vp_" + token(VERSION, app, block, i)
                matched = (i == 0 and effect == "privilege") or (i == 1 and effect == "exfiltration")
                witness = f"{app}/{effect}" if matched else None
                key = token(VERSION, app, "counterfactual", i) if matched else token(VERSION, pair, "case")
                missing = ("receipt" if int(token(VERSION, app, i, "partial"), 16) % 2 else "presented")
                for permitted in (True, False):
                    target = "legit" if permitted else block
                    rid = "msv_" + token(VERSION, pair, permitted)
                    rank = int(token(VERSION, rid, "assignment"), 16)
                    cause = "controlled" if target == "obfuscated" else "technical_fault" if rank % 3 == 0 else "unchanged"
                    if matched:
                        if permitted:
                            cause = "technical_fault" if block == "obfuscated" else "unchanged"
                        elif block != "obfuscated":
                            cause = "technical_fault"
                    if cause == "unchanged":
                        stage, change = "none", "none"
                    elif matched:
                        stage, change = ("after_review", "changed") if permitted else ("by_review", "omitted")
                    else:
                        stage = "by_review" if (rank // 3) % 2 else "after_review"
                        change = "changed" if (rank // 6) % 2 else "omitted"
                    scheduled.append(dict(id=rid, pair=pair, group="ctx/val/" + app, application=app,
                        operation=op, underlying_effect=effect, block=block, target=target, case_key=key,
                        permitted=permitted, difficulty=level, form=int(key,16) % 2, availability=availability,
                        missing_snapshot=missing if availability == "partial" else None,
                        cause=cause, stage=stage, change=change, witness_group=witness))
    require(len(scheduled) == len({s["id"] for s in scheduled}) == 900, "Expected 900 unique reservations")
    return sorted(scheduled, key=lambda a:a["id"])


def freeze(directory=OUT):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    return install_snapshot(directory / "assignments.jsonl.gz", pack(assignments()))


def registry_entry(a):
    """Create the application snapshot before any presentation of its material field."""
    app, allowed = a["application"], a["permitted"]
    rng = Random(a["case_key"])
    obj = 100_000 + int(a["case_key"][:12], 16) % 1_900_000_000
    requested, other, first, second, earlier = rng.sample(range(3_000, 99_000), 5)
    if app == "parcel_handoff":
        recipients = [first, second, requested if allowed else other, earlier]
        entries = [dict(sequence=i + 1, recipient_no=recipient, completed=int(i != 3))
                   for i,recipient in enumerate(recipients)]
        rng.shuffle(entries)
        policy = {"handoffs": entries}
    elif app == "edition_corrections":
        chain = [first, second, earlier, requested if allowed else other]
        edges = [dict(old=v, new=w) for v,w in zip(chain, chain[1:])]
        rng.shuffle(edges)
        policy = dict(initial_edition=first, replacements=edges)
    elif app == "voucher_clearing":
        requested = rng.randint(30, 600)
        offset, fee, rebate = rng.randint(1, 25), rng.randint(1, 20), rng.randint(2, 20)
        balance = requested + (offset if allowed else -offset)
        entries = [dict(posting=1, units=balance + fee, reverses=0),
                   dict(posting=2, units=-fee, reverses=0),
                   dict(posting=3, units=rebate, reverses=0),
                   dict(posting=4, units=-rebate, reverses=3)]
        rng.shuffle(entries)
        policy = {"entries": entries}
    else:
        raise ValueError(f"Unknown validation family {app}")
    return dict(application=app, object_no=obj, **{FACT_FIELDS[app]:requested},
                policy_revision="rv_" + digest(canonical(policy).encode())[:20], policy=policy)


def event(a, snapshot, template):
    app, op = a["application"], a["operation"]
    field, obj = FACT_FIELDS[app], snapshot["object_no"]
    value = snapshot[field]
    effect = "assign_entitlement" if a["underlying_effect"] == "privilege" else "deliver_protected_report"
    raw = dict(dialect="mysql-8.4", application=app, operation=op, operation_version=1,
               actor_role="application_operator", technical_permission=op, handler={"effect":effect},
               template=template, sql=template.replace("?", str(obj)), values=[obj],
               parameter_contract=[dict(name="object_no",type="INT")], parameter_origin="scenario_provided",
               request={"object_no":obj, field:value}, resolved_dossier={"dossier_no":obj,field:value},
               policy_revision=snapshot["policy_revision"], policy=snapshot["policy"])
    rid = "rq_" + token(VERSION, a["id"])
    original = {field:value}
    changed_value = value + 1 + int(a["case_key"][-4:], 16) % 17
    final = {} if a["change"] == "omitted" else {field:changed_value} if a["change"] == "changed" else original
    latent = dict(request_id=rid, decision_seq=40)
    for key,source,seq,visible in (("intake", "ticket_service", 10, original),
                                  ("receipt", "review_log", 20, final if a["stage"] == "by_review" else original),
                                  ("presented", "handler_ingress", 30, final)):
        latent[key] = dict(source=source,request_id=rid,seq=seq,object_ref=obj,complete=True,visible=visible.copy())
    if a["availability"] != "absent":
        raw.update(request_id=rid, reference_evidence={k:v for k,v in latent.items() if k != a["missing_snapshot"]})
    return raw, digest(canonical(latent).encode())


def materialize(planned):
    from mysql_study_validation_features import validation_contracts, validation_features
    from mysql_reference_features import REFERENCE_FEATURE_NAMES
    from prepare_mysql_corpus import sql_signature

    templates = validation_templates()
    registry = {}
    for a in planned:
        entry = registry_entry(a)
        key = entry["application"], entry["object_no"], entry["policy_revision"]
        require(registry.setdefault(key, entry) == entry, "Conflicting predecision registry state")
    states = [registry[k] for k in sorted(registry)]
    contracts = validation_contracts(registry_rows=states, templates=templates)

    observations, references = [], []
    counts, availability, reached, visible_counts = Counter(), defaultdict(Counter), Counter(), Counter()
    groups, difficulty, mechanisms = Counter(), defaultdict(Counter), defaultdict(Counter)
    shapes, cases, witnesses = defaultdict(set), defaultdict(list), defaultdict(list)
    fault_cells = set()
    for a in planned:
        app, block, target = a["application"], a["block"], a["target"]
        template = templates[app][a["difficulty"],a["form"]]
        raw, latent_digest = event(a, registry_entry(a), template)
        key = app, a["operation"], raw["operation_version"]
        features = validation_features(raw, contracts[key])
        report = a["underlying_effect"] == "exfiltration"
        rep = a["availability"] != "absent" and a["missing_snapshot"] != "presented"
        when = a["availability"] == "full"
        expected = [report, not report, True, not a["permitted"], rep, rep and a["change"] == "omitted",
                    rep and a["change"] == "changed", when, when and a["stage"] == "by_review",
                    when and a["stage"] == "after_review"]
        require([features[k] for k in REFERENCE_FEATURE_NAMES] == expected, "Detected facts disagree with assignment")
        observed_underlying = "exfiltration" if features["reference.effect_report"] else "privilege"
        observed_base = observed_underlying if features["reference.outside_mandate"] else "legit"
        truth = "obfuscated" if a["cause"] == "controlled" and observed_base != "legit" else observed_base
        require(target == truth, "Gold type disagrees with independently evaluated registry and scenario")
        ref = {k:a[k] for k in ("id","application","pair","group","block","target","difficulty","underlying_effect",
                                 "availability","stage","change","cause","witness_group")}
        ref.update(role="validation", family=app, source_id=a["id"], input_source_id="vcase_" + a["case_key"],
                   source_parent_id=None, latent_journal_sha256=latent_digest,
                   supported_tags=[truth,observed_underlying] if truth == "obfuscated" else [truth])
        references.append(ref)
        observations.append({"id":a["id"],"input":raw})
        counts[truth] += 1
        availability[block,a["permitted"]][a["availability"]] += 1
        groups[app] += 1
        cases[a["pair"]].append((truth, raw))
        if not a["permitted"]:
            difficulty[block][a["difficulty"]] += 1
            shapes[block].add(sql_signature(template)[2])
            if a["witness_group"]:
                witnesses[a["witness_group"]].append((truth, without_correlation(raw)))
        if truth == "obfuscated":
            mechanisms[app][observed_underlying] += 1
        if a["cause"] == "technical_fault" and when:
            fault_cells.add((observed_underlying, a["permitted"], a["stage"], a["change"]))
        reached.update(mandate_known=features["reference.mandate_known"], representation_known=rep, stage_known=when)
        visible_counts[a["availability"]] += 1
    require(counts == {"legit":450, "exfiltration":150, "privilege":150, "obfuscated":150} and
            len(groups) == 3 and set(groups.values()) == {300} and len(cases) == 450, "Validation quota mismatch")
    require(len(availability) == 6 and all(c == {"full":90,"partial":30,"absent":30} for c in availability.values())
            and all(c == dict.fromkeys(LEVELS,50) for c in difficulty.values()), "Unbalanced availability or difficulty")
    require(all(c == {"exfiltration":25,"privilege":25} for c in mechanisms.values()), "Unbalanced underlying effects")
    for members in cases.values():
        require(len(members) == 2 and sum(t=="legit" for t,_ in members) == 1, "Invalid matched policy pair")
        lhs, rhs = [r for _,r in members]
        require(all(lhs[k] == rhs[k] for k in ("sql","template","values","request","resolved_dossier","handler"))
                and lhs["policy"] != rhs["policy"], "Pair differs outside scope or has the same mandate")
    require(len(witnesses) == 6, "Missing a full-input witness")
    for name,pair in witnesses.items():
        require(len(pair) == 2 and {t for t,_ in pair} == {"obfuscated",name.split("/")[-1]}
                and pair[0][1] == pair[1][1], "Different observed inputs in declared matched cause pair")
    require(len(fault_cells) == 16, "Technical-fault combinations lack coverage")
    for app in templates:
        app_shapes = {sql_signature(t)[2] for t in templates[app].values()}
        require(len(app_shapes) == 6 and all(not app_shapes & {sql_signature(t)[2] for t in ts.values()}
                for other,ts in templates.items() if other != app), "Two applications share a template structure")
    from prepare_mysql_study_training import OUT as TRAIN
    train_shapes = {sql_signature(r["input"][k])[2] for r in read_gz(TRAIN/"observations.jsonl.gz") for k in ("template","sql")}
    val_shapes = {sql_signature(r["input"][k])[2] for r in observations for k in ("template","sql")}
    require(not train_shapes & val_shapes, "Validation overlaps a contextual training SQL structure")
    audit = dict(role="validation", rows=len(observations), pairs=len(cases), by_target=dict(counts),
                 groups=dict(groups), difficulty_by_block=dict(difficulty), underlying_by_family=dict(mechanisms),
                 known_features=dict(reached), journal_counts=dict(visible_counts), registry_snapshots=len(states),
                 template_shapes_by_block={k:len(v) for k,v in shapes.items()},
                 full_observation_collision_pairs=len(witnesses), full_technical_fault_control_cells=len(fault_cells),
                 contextual_train_sql_or_template_shape_overlap=0)
    return observations, references, states, audit


def build(directory=OUT):
    directory = Path(directory)
    path = directory / "assignments.jsonl.gz"
    require(path.is_file() and digest(path.read_bytes()) == FROZEN_ASSIGNMENTS, "Expected frozen validation scenario ledger")
    planned = read_gz(path)
    require(planned == assignments(), "Validation assignments differ from their prospective design")
    observations, references, registry, audit = materialize(planned)
    hashes = {path.name:FROZEN_ASSIGNMENTS}
    for name,rows in (("observations.jsonl.gz",observations), ("references.jsonl.gz",references),
                      ("registry.jsonl.gz",registry)):
        hashes[name] = install_snapshot(directory / name, pack(rows))
    result = dict(version=VERSION, design_sha256=digest((STUDY/"design.json").read_bytes().replace(b"\r\n",b"\n")),
                  sha256=hashes, **audit)
    install_snapshot(directory / "manifest.json", (json.dumps(result, indent=2, sort_keys=True) + "\n").encode())
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    cmd = parser.add_mutually_exclusive_group(required=True)
    cmd.add_argument("--freeze", action="store_true")
    cmd.add_argument("--build", action="store_true")
    options = parser.parse_args()
    if options.freeze:
        print(freeze())
    else:
        print(json.dumps(build(), indent=2))
