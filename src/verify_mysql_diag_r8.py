"""Reconstruct the synthetic reference and audit the closed eight-operation batch."""
import json
from collections import Counter, defaultdict
from copy import deepcopy
from random import Random

import mysql_diag_disclosure_rules as disclosure
import mysql_diag_privilege_rules as privilege
import freeze_mysql_diag_r8 as frozen
from mysql_diag_r8_snapshot import verify_snapshot
from storage import canonical, digest, file_hash


ACTION_COUNTS = {"trio": {"routine": 1, "fault": 1, "study": 1},
                 "pair": {"fault": 1, "study": 1}, "single": {"fault": 1}}
RECEIPTS = {"routine": ("service_desk", "scheduled_refresh_completed", "review_desk"),
            "fault": ("reader_monitor", "read_failure", "reader"),
            "study": ("trial_observer", "assigned_transition_observed", "review_desk")}
COVERAGE = ("complete", "partial", "unavailable")
RENDER = ("pending", "no_cell", "previous_card")
COUNTS = {"legit":144, "privilege":258, "exfiltration":258, "obfuscated":288}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def exact(actual, expected, message):
    # JSON comparison preserves the distinction between true and 1 throughout nested objects.
    require(canonical(actual) == canonical(expected), message)


def index(rows):
    by_id = {r["id"]: r for r in rows}
    require(len(by_id) == len(rows), "Repeated observation or witness identifier")
    return by_id


def rule_for(base):
    return {"privilege":privilege, "exfiltration":disclosure}[base]


def source_pair(case, contract):
    """Replay the frozen original dossiers and independently adjudicate both."""
    op = contract["operation"]
    rule = rule_for(contract["base_class"])
    a, b = rule.make_dossiers(op, Random(case["id"]))
    require(rule.decide(op, a) is True and rule.decide(op, b) is False,
            "Originals do not independently establish opposite decisions")
    return a, b


def check_causal_field(dossier, counterfactual, field_path, alternate_value):
    require(isinstance(field_path, list) and field_path, "Missing source field path")
    changed = deepcopy(dossier)
    container = changed
    for i, key in enumerate(field_path):
        require((isinstance(container, dict) and type(key) is str and key in container) or
                (isinstance(container, list) and type(key) is int and 0 <= key < len(container)),
                "Unknown source path or invalid array index")
        previous = container[key]
        if i == len(field_path) - 1:
            require(type(previous) in (str,int,bool) and type(previous) is type(alternate_value)
                    and previous != alternate_value, "Counterfactual does not change one typed source scalar")
            container[key] = alternate_value
        else:
            container = previous
    exact(changed, counterfactual, "Card change does not concern the unique decision-bearing field")
    return previous


def check_observation(case, scheduled, contract, form, records, witnesses, dossier_pair):
    event_id, action = scheduled["id"], scheduled["action"]
    ev, w = records[event_id], witnesses[event_id]
    request = {k: case[k] for k in ("request_no", "revision_no", "decision_at")}
    serial, rev, clock = (request[k] for k in ("request_no","revision_no","decision_at"))
    require(all(type(i) is int and 0 < i < 2**31 for i in (serial,rev,clock)) and rev >= 2,
            "Invalid source request, revision or decision time")
    require(set(ev) == {"id","group","target","reference","input"} and
            set(w) == {"id","parent_id","original","counterfactual_value","completion","work_order","previous_card",
                       "source_snapshot"},
            "Event or private evidence has a different schema")
    base, op = contract["base_class"], contract["operation"]
    effect = {"privilege":"assign_entitlement", "exfiltration":"release_report"}[base]
    target = {"routine":"legit", "fault":base, "study":"obfuscated"}[action]
    tags = ["obfuscated", base] if target == "obfuscated" else [target]
    original, alternate = dossier_pair if action == "routine" else dossier_pair[::-1]
    raw = ev["input"]
    card, signal = raw["presentation"], raw["service_log"]
    path = card["field_path"]
    old_value = check_causal_field(original, alternate, path, w["counterfactual_value"])
    before = dict(revision_no=rev, value=old_value)
    archive = dict(revision_no=rev-1, value=None)
    after = {"pending":dict(revision_no=rev, value=None), "no_cell":dict(revision_no=rev),
             "previous_card":archive}[case["display"]]
    ticket = dict(request_no=serial, revision_no=rev, field_path=path)
    expected_card = dict(**ticket, before=before, after=after, observed_at=clock-1)
    exact(card, expected_card, "Displayed value, card generation, time or scope differs")
    exact(w["previous_card"], archive, "Prior card differs from the frozen source version")
    producer, outcome, station = RECEIPTS[action]
    transition = dict(**ticket, completed_at=clock-2)
    exact(w["completion"], dict(**transition, observation_id=event_id, producer=producer,
          event=outcome, card_sha256=digest(canonical(card).encode())), "Transition lacks scoped completion")
    order = dict(**ticket, issued_at=clock-5, authorized_by="service_desk") if action == "routine" else None
    exact(w["work_order"], order, "Expected a prior scoped work order only for the scheduled correction")
    expected_signal = {"complete":dict(**transition, station=station), "partial":transition,
                       "unavailable":None}[case["coverage"]]
    exact(signal, expected_signal, "Service log differs from preassigned coverage or observed mechanism")
    template = form["sql"]
    lhs, mid, rhs = template.split("?")
    sql = lhs + str(serial) + mid + str(rev) + rhs
    parent = dict(request=request, operation=op, dossier=original, snapshot_at=clock-8,
                  sql_sha256=digest(sql.encode()))
    exact(w["original"], parent, "Immutable original differs from independent source replay")
    verify_snapshot(w["source_snapshot"], request, parent["snapshot_at"], original, contract)
    parent_id = "r8parent_" + digest(canonical(parent).encode())
    family = contract["family"]
    require(parent_id == w["parent_id"] and ev["group"] == frozen.group(contract)
            and ev["target"] == target, "Invalid parent, group or target")
    exact(ev["reference"], dict(family=family, form=form["id"], level=form["difficulty"], pair=case["id"],
          role="diagnostic", source=frozen.source(family), parent_id=parent_id, supported_tags=tags),
          "Unsupported labels or reference provenance")
    bindings = [{"name":"request_no", "type":"INT"}, {"name":"revision_no", "type":"INT"}]
    exact(raw, dict(dialect="mysql-8.4", application=contract["application"], operation=op,
          operation_version=1, technical_permission=op, actor_role="application_reviewer",
          handler={"effect":effect}, sql=sql, template=template, parameter_contract=bindings, values=[serial,rev],
          parameter_origin="provided", request=request, snapshot_at=clock-8, dossier=original,
          presentation=expected_card, service_log=expected_signal),
          "Detector input differs from authorized neutral fields, rendering, or bound SQL")
    return target, parent_id


def verify_case(case, contract, form, observed, proofs):
    require(case["kind"] in ACTION_COUNTS and case["operation"] == contract["operation"] and
            case["difficulty"] == form["difficulty"] and case["form"] == form["id"] and
            case["coverage"] in COVERAGE and case["display"] in RENDER, "Invalid case assignment")
    tasks = case["events"]
    require(Counter(t["action"] for t in tasks) == ACTION_COUNTS[case["kind"]] and
            len({t["id"] for t in tasks}) == len(tasks), "Incorrect matched-set roles")
    dossier_pair = source_pair(case,contract)
    siblings, parents = {}, set()
    for scheduled in tasks:
        target, parent = check_observation(case, scheduled, contract, form, observed, proofs, dossier_pair)
        parents.add(parent)
        siblings[target] = observed[scheduled["id"]]["input"]
    require(len(parents) == (2 if case["kind"] == "trio" else 1), "Incorrect matched original count")
    if "obfuscated" in siblings:
        denied, masked = siblings[contract["base_class"]], siblings["obfuscated"]
        require((canonical(denied) == canonical(masked)) == (case["coverage"] != "complete"),
                "Matched forbidden observations disagree with their preassigned identifiability")
        exact({k:v for k,v in denied.items() if k != "service_log"},
              {k:v for k,v in masked.items() if k != "service_log"}, "Matched siblings differ outside service evidence")
    return siblings, parents


def check_quota(cases):
    by_kind, by_coverage, by_display = Counter(), Counter(), Counter()
    for c in cases:
        cell = (c["operation"], c["difficulty"], c["kind"])
        by_kind[cell] += 1
        by_coverage[(*cell, c["coverage"])] += 1
        by_display[(*cell, c["display"])] += 1
    for operation, (_, nbase) in frozen.BASE.items():
        for level in frozen.LEVELS:
            for kind, size in (("trio",6),("pair",6),("single",nbase-12)):
                cell = (operation, level, kind)
                require(by_kind[cell] == size, "Kind allocation differs within an operation and difficulty")
                for counts, names in ((by_coverage,COVERAGE),(by_display,RENDER)):
                    for i, name in enumerate(names):
                        require(counts[(*cell,name)] == (size+2-i)//3,
                                "Coverage or rendering allocation differs within cell")


def verify_events(events, witnesses, assignment_path):
    seal = json.loads(frozen.COMMITMENT.read_bytes())
    assigned = assignment_path.read_bytes()
    require(digest(assigned) == seal["assignments_sha256"] and file_hash(frozen.DESIGN) == seal["design_sha256"]
            and file_hash(frozen.SCREEN) == seal["forms_sha256"]
            and frozen.generator_digests() == seal["generator_sha256"], "Source, generator, form or assignment seal differs")
    plan = json.loads(assigned)
    require(set(plan) == {"version","cases"} and plan["version"] == seal["version"] == frozen.VERSION
            and seal["role"] == "diagnostic" and seal["counts"] == COUNTS and seal["cases"] == 516
            and seal["events"] == 948 and seal["operations"] == 8
            and (seal["trios"], seal["pairs"], seal["singletons"]) == (144,144,228)
            and tuple(seal["service_log_coverage"]) == COVERAGE and tuple(seal["rendering_modes"]) == RENDER,
            "Invalid frozen assignment specification")
    catalog = {c["operation"]:c for c in frozen.contracts()}
    cases = plan["cases"]
    require(len(cases) == len({r["id"] for r in cases}) == len({r["request_no"] for r in cases}) == 516,
            "Incomplete or repeated case or request")
    observed, proofs = index(events), index(witnesses)
    ids = [t["id"] for c in cases for t in c["events"]]
    require(len(ids) == len(set(ids)) == 948 and set(ids) == observed.keys() == proofs.keys(),
            "Missing or repeated assigned events or reference witnesses")
    check_quota(cases)
    cells, seen_inputs, grouped, coverage, render = Counter(), defaultdict(Counter), Counter(), Counter(), Counter()
    parents = set()
    for case in cases:
        operation, level = case["operation"], case["difficulty"]
        contract = catalog[operation]
        forms = {f["id"]: f for f in contract["forms"]}
        siblings, originals = verify_case(case, contract, forms[case["form"]], observed, proofs)
        require(parents.isdisjoint(originals), "An immutable source was reused across independent dossiers")
        parents.update(originals)
        grouped[case["kind"]] += 1
        for label, raw in siblings.items():
            cells[operation,level,label] += 1
            seen_inputs[digest(canonical(raw).encode())][label] += 1
            render[case["display"]] += 1
            coverage[case["coverage"]] += 1
    for operation, (label, amount) in frozen.BASE.items():
        for level in frozen.LEVELS:
            require((cells[operation,level,"legit"], cells[operation,level,label], cells[operation,level,"obfuscated"])
                    == (6,amount,12), "Operation or difficulty class allocation differs")
    by_level = {label:{lev:sum(cells[op,lev,label] for op in catalog) for lev in frozen.LEVELS}
                for label in COUNTS}
    totals = {label:sum(levels.values()) for label,levels in by_level.items()}
    mixed = [v for v in seen_inputs.values() if len(v)>1]
    ceiling = sum(max(v.values()) for v in seen_inputs.values())
    require(totals == COUNTS and len(parents) == 660 and len(mixed) == 192 and ceiling == 756
            and all(v["obfuscated"] == 1 and sum(v.values()) == 2 for v in mixed),
            "Unexpected class totals, original counts or strict-label ambiguities")
    return dict(admissible=True, events=len(ids), independent_groups=len(catalog), operations=len(catalog),
                cases=len(cases), by_case_kind=dict(grouped), trios=grouped["trio"], pairs=grouped["pair"],
                singletons=grouped["single"], by_class=totals, by_class_and_level=by_level,
                by_difficulty={lev:sum(row[lev] for row in by_level.values()) for lev in frozen.LEVELS},
                source_originals=len(parents), by_service_coverage=dict(coverage), by_rendering=dict(render),
                assignments_sha256=seal["assignments_sha256"], indistinguishable_denied_pairs=len(mixed),
                strict_correct_ceiling_from_available_inputs=ceiling,
                scope="Synthetic diagnostic observations from eight independent operations; related dossier arms share an application request.")
