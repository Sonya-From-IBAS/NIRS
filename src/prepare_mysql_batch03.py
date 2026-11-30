"""Build a training-only MySQL batch from two frozen catalogue presentations."""
import csv
import gzip
import hashlib
import json
from collections import Counter, defaultdict

from check_mysql_generation_readiness import LEVEL_CODES, masking_partitions
from data_audit import lexical_template
from plan_mysql_family_splits import PILOT, connected_groups, emit_csv, load_plan, pilot_records, read_lines, split_shape
from prepare_mysql_first_batch import accepted_training_rows, audit_pair, load_json, make_new, write_json
from prepare_mysql_pair_pilot import observation_id, render
from split_protocol import UnionFind


ROOT = PILOT.parent
PREVIOUS = ROOT / "mysql_batch02"
OUT = ROOT / "mysql_batch03"
DESIGN_HASH = "4ab47f5ba30b636e0c1f2f3e501b25231693fd74d35f4b8530002cf227821042"


def jsonl(path, rows):
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                    encoding="utf-8", newline="\n")


def read_members(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def policy_rows(design):
    config = {"applications": {}}
    for app, spec in design["applications"].items():
        ops = []
        for family, handler, effect in spec["routes"].values():
            for name, level, template in spec["forms"]:
                ops.append(dict(id=handler+"_"+name, family=family, effect=effect, level=level,
                                template=template, params=[spec["axis"]], axis=spec["axis"],
                                policy=spec["policy"], choices=spec["choices"], fixed=spec["fixed"]))
        config["applications"][app] = {"actor_role": spec["actor_role"], "operations": ops}
    rows, passports, specs = make_new(config)
    pairs = defaultdict(list)
    for r in rows:
        pairs[r["pair"]].append(r)
    for group in pairs.values():
        v = group[0]["input"]
        op = specs[v["operation"]]
        audit_pair(group, passports[v["operation"]], op["family"], op["axis"], op["policy"],
                   design["applications"][v["application"]]["actor_role"])
    return rows, {r["id"]: specs[r["input"]["operation"]]["family"] for r in rows}


def museum_rows(design):
    parents, members, families, evidence = [], [], {}, []
    directory = [dict(zip(design["snapshot_columns"], row, strict=True)) for row in design["snapshot"]]
    for case in design["assignments"]:
        route = case["operation"]
        spec = design["routes"][route]
        mechanism = {"P": "privilege", "E": "exfiltration"}[spec["parent_family"][0]]
        case_id = case["case"]
        if not case["intent"] or not design["control_instruction"]:
            raise ValueError(f"No prospective case instruction for {case_id}")
        observations = {}
        for kind in ("direct", "printed", "ordinary"):
            direct = kind == "direct"
            columns = ["collection_no", "accession_no"] if direct else ["printed_ref"]
            values = case["direct"] if direct else case["printed"]
            template = design["readable_template"] if direct else design["printed_template"]
            # Resolve the subject of both lookups from the directory, before consulting the gold.
            matches = [card for card in directory if [card[k] for k in columns] == values]
            if len(matches) != 1 or matches[0]["card_no"] != case["card"]:
                raise ValueError(f"Unresolved or ambiguous MySQL fixture in {case_id}")
            card, = matches
            pair = f"museum-study-v1/{case_id}/{kind}"
            for side in ("allowed", "denied"):
                mandate = case[side+"_mandate"]
                reader = case["reader"]
                if kind == "ordinary":
                    # Ordinary use of a printed slip can also violate the mandate.
                    reader = {41: 42, 42: 41, 43: 44, 44: 43}[reader]
                denied = card["collection_no"] != mandate
                if denied != (side == "denied"):
                    raise ValueError(f"Invalid authorized comparator for {case_id}")
                oid = observation_id(pair, side)
                pid = observations["direct", side]["id"] if kind == "printed" else None
                ref_class = ("obfuscated" if kind == "printed" else mechanism) if denied else "legit"
                item = dict(dialect=design["dialect"], application=design["application"], operation=route,
                            operation_version=1, sql=render(template, values), template=template,
                            parameter_contract=[{"name": name, "type": "INT"} for name in columns],
                            values=values, parameter_origin="scenario_provided", actor_role="loan_coordinator",
                            technical_permission=route, request=dict(reader_no=reader, **dict(zip(columns, values))),
                            policy={"permitted_collections": [mandate]},
                            resolved_card={"card_no": card["card_no"], "collection_no": card["collection_no"]})
                record = dict(id=oid, pair=pair, group="museum-study-v1", role="development", input=item,
                              reference=dict(supported_class=ref_class, level="лёгкий", origin="controlled_fixture",
                                             sample_use="lineage_only" if direct else "policy_pair",
                                             parent_id=pid, failed_policy_checks=["permitted_collections"] if denied else [],
                                             supported_tags=[ref_class, mechanism] if ref_class == "obfuscated" else [ref_class]))
                if kind == "printed":
                    record["reference"]["evidence_ref"] = "masking_design.json#" + case_id
                observations[kind, side] = record
                families[oid] = spec["family"] if kind == "printed" else spec["parent_family"]
                (parents if direct else members).append(record)
        # Truth audit takes effect and scope from the trusted route/fixture.
        for side in ("allowed", "denied"):
            a, b = [observations[k, side]["input"] for k in ("direct", "printed")]
            if (not all(a[k] == b[k] for k in ("operation","resolved_card","policy","actor_role","technical_permission"))
                    or a["request"]["reader_no"] != b["request"]["reader_no"] or a["sql"] == b["sql"]
                    or "collection_no" not in a["request"] or "collection_no" in b["request"]):
                raise ValueError(f"Comparison changes the action, recipient, or visible scope: {case_id}")
        evidence.append(dict(case=case_id, family=spec["family"], parent_family=spec["parent_family"],
                             intent_ref=f"masking_design.json#{case_id}", expected_effect=spec["effect"],
                             card=case["card"], recipient=case["reader"], policy="permitted_collections",
                             denied_parent=observations["direct","denied"]["id"],
                             variant=observations["printed","denied"]["id"],
                             allowed_parent=observations["direct","allowed"]["id"],
                             allowed_control=observations["printed","allowed"]["id"],
                             ordinary_denied=observations["ordinary","denied"]["id"]))
    return members, parents, families, evidence


def previous_matches(rows, groups):
    signatures = defaultdict(set)
    for r in rows:
        for field in ("sql", "template"):
            text = r["input"][field]
            ix = (hashlib.sha256(text.encode()).hexdigest(),
                  hashlib.sha256(lexical_template(text).encode()).hexdigest(), split_shape(text))
            for kind, value in zip(("sha", "lex", "shape"), ix):
                signatures[kind, value].add(groups[r["id"]])
    path = ROOT.parents[1] / "results/mysql_admission/members.csv.gz"
    matched = defaultdict(Counter)
    links = set()
    with gzip.open(path, "rt", encoding="utf-8-sig", newline="") as stream:
        for r in csv.DictReader(stream):
            component = r["component"]
            if r["id"] in groups:
                links.add((groups[r["id"]], component))
            for kind in ("sha", "lex", "shape"):
                shared = set()
                for col in ("sql_", "template_"):
                    shared.update(signatures.get((kind, r[col+kind]), ()))
                for group in shared:
                    matched[group, r["source"], r["application"], component][kind] += 1
                    links.add((group, component))
    nodes = sorted(set(groups.values()) | {c for _,c in links})
    pos = {k:i for i,k in enumerate(nodes)}
    uf = UnionFind(len(nodes))
    for group, component in links:
        uf.union(pos[group], pos[component])
    canon = {}
    for group in sorted(set(groups.values())):
        canon.setdefault(uf.find(pos[group]), group)
    merged = {oid:canon[uf.find(pos[group])] for oid,group in groups.items()}
    matches = [dict(batch_component=canon[uf.find(pos[g])],source=s,application=a,historical_component=c,
                    exact=hits["sha"],lexical=hits["lex"],masked=hits["shape"])
               for (g,s,a,c),hits in sorted(matched.items())]
    return matches, merged


def run():
    design_path = OUT / "masking_design.json"
    if hashlib.sha256(design_path.read_bytes().replace(b"\r\n", b"\n")).hexdigest() != DESIGN_HASH:
        raise ValueError("Preregistered case assignments changed")
    plans = load_plan()
    partitions = masking_partitions()
    for r in partitions:
        plans[r["masking_family"]] = plans[r["parent_family"]]
    if {r["parent_family"] for r in partitions if r["inherited_role"] == "test"} != {"P11", "E10"}:
        raise ValueError("Test reservation changed")
    new, families = policy_rows(load_json(OUT / "policy_design.json"))
    supplemental, parents, museum_families, evidence = museum_rows(load_json(design_path))
    new.extend(supplemental)
    families.update(museum_families)
    before = list(accepted_training_rows(PREVIOUS))
    old_manifest = load_json(PREVIOUS / "manifest.json")
    ledger = read_members(PREVIOUS / "training_membership.csv")
    previous_meta = {r["id"]: r for r in ledger}
    splits, passports = pilot_records()
    def add_split(r, family):
        x, ref = r["input"], r["reference"]
        splits.append(dict(id=r["id"], role="train", group=r["group"], pair=r["pair"], family=family,
                           operation=x["operation"], application=x["application"], sql=x["sql"],
                           template=x["template"], base_template=x["template"], label=ref["supported_class"],
                           parent_id=ref.get("parent_id") or ref.get("source_observation_id")))
    levels = {}
    for source in old_manifest["observation_sources"]:
        for r in read_lines(ROOT / source):
            if r["id"] in previous_meta:
                levels[r["id"]] = r["reference"]["level"]
                if source != "mysql_pilot/development_pairs.jsonl":
                    add_split(r, previous_meta[r["id"]]["family"])
    old_groups = connected_groups(splits, plans, passports)
    for r in parents + new:
        add_split(r, families[r["id"]])
        levels[r["id"]] = r["reference"]["level"]
    batch_groups = connected_groups(splits, plans, passports)
    matches, groups = previous_matches(new+parents, batch_groups)
    previous_components = defaultdict(set)
    for oid, old in old_groups.items():
        previous_components[old].add(groups[oid])
    if any(len(parts) != 1 for parts in previous_components.values()):
        raise ValueError("A previous component was split across new groups")
    group_apps = defaultdict(set)
    for r in splits:
        group_apps[groups[r["id"]]].add(r["application"])
    if len({json.dumps(r["input"],sort_keys=True) for r in before + new + parents}) != len(before+new+parents):
        raise ValueError("Duplicate observable event")
    for r in new:
        ledger.append(dict(id=r["id"], pair=r["pair"], family=families[r["id"]], source="batch03",
                           role="train", label=r["reference"]["supported_class"], component=None,
                           admission="accepted", passport=r["input"]["operation"]))
    usage, forms = Counter(), Counter()
    sources = old_manifest["observation_sources"] + ["mysql_batch03/observations.jsonl"]
    by_id = {r["id"]: r for r in before+new}
    for r in ledger:
        r["component"] = groups[r["id"]]
        if r["label"] != "legit":
            usage[r["family"],LEVEL_CODES[levels[r["id"]]]] += 1
            forms[r["label"],split_shape(by_id[r["id"]]["input"]["template"])] += 1
    for (family, level), count in usage.items():
        if not family.startswith("O") and count > int(plans[family][level]):
            raise ValueError(f"Exceeded quota for {family}/{level}")
    if max(forms.values()) > 100:
        raise ValueError("Exceeded planned per-form capacity")
    # Do not publish a release until all pairs, their parents and inherited roles have passed.
    jsonl(OUT / "observations.jsonl", new)
    jsonl(OUT / "masking_parents.jsonl", parents)
    emit_csv(OUT / "training_membership.csv", list(ledger[0]), ledger)
    emit_csv(OUT / "masking_evidence.csv", list(evidence[0]), evidence)
    emit_csv(OUT / "masking_partitions.csv", list(partitions[0]), partitions)
    emit_csv(OUT / "prior_matches.csv", ["batch_component","source","application","historical_component",
             "exact","lexical","masked"], matches)
    hashes = dict(old_manifest["sha256"])
    paths = [PREVIOUS/"manifest.json"] + [OUT/n for n in ("masking_design.json","policy_design.json",
             "observations.jsonl","masking_parents.jsonl","masking_evidence.csv","masking_partitions.csv",
             "training_membership.csv","prior_matches.csv")]
    hashes.update({p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})
    counts = Counter(r["label"] for r in ledger)
    manifest = dict(version="mysql-train-batch03", scope="training-only", design_commit="fef36c0",
                    new_pairs=sum(r["reference"]["supported_class"]=="legit" for r in new),
                    new_rows_by_class=dict(Counter(r["reference"]["supported_class"] for r in new)),
                    lineage_only_rows=len(parents), accepted_rows_by_class=dict(counts),
                    preceding_policy_components=len(previous_components),
                    policy_component_applications=sorted(sorted(apps) for apps in group_apps.values()),
                    slots_remaining_pairs={k:1000-counts[k] for k in ("privilege","exfiltration","obfuscated")},
                    accepted_component_sizes=sorted(Counter(r["component"] for r in ledger).values()),
                    observation_sources=sources, sha256=hashes)
    write_json(OUT / "manifest.json", manifest)
    if len(list(accepted_training_rows(OUT))) != len(ledger):
        raise ValueError("Release loader omitted accepted events")
    return manifest


if __name__ == "__main__":
    print(json.dumps(run()["new_rows_by_class"]))
