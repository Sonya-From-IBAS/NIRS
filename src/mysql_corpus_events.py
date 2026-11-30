"""Reconstruct paired application events from the registered report and mandate."""
from random import Random

from mysql_corpus_design import LABEL, LEVEL, token
from mysql_corpus_forms import FORMS, KEYS
from mysql_corpus_policy import axis, make_contract, permitted
from prepare_mysql_pair_pilot import render


def fixture(case):
    rng = Random(case["seed"])
    family = case["contract"]
    facts, allowed, denied = make_contract(family, rng)
    other, _, _ = make_contract(family, rng)
    columns = sorted(set(k for keys in KEYS.values() for k in keys) - {"business_value"})
    numbers = rng.sample(range(10001, 990000), len(columns) * 2)
    records = []
    for i, context in enumerate((facts, other)):
        base = rng.randrange(5, 80)
        lines = [dict(line_no=j+1, period_no=j//2+1, section_no=j%2+1,
                      units=base+j*rng.randrange(1,4), priority=(j+i)%3+1, active_flag=int(j%3!=1))
                 for j in range(8)]
        keys = dict(zip(columns, numbers[i*len(columns):(i+1)*len(columns)]))
        keys["business_value"] = context[axis(family)]
        records.append(dict(keys=keys, facts=context, lines=lines))
    selected = records[0]["keys"]["dossier_no"]
    rng.shuffle(records)
    return dict(case=case["case"], selected=selected, directory=records,
                destination=rng.randrange(100,3000), principal=rng.randrange(100,3000),
                mandates=[allowed,denied])


def template_for(case, mode):
    name = case["report"]
    form = next(f for f in FORMS[case["role"],case["level"]] if f.name == name)
    predicate = " AND ".join(f"r.{field} = ?" for field in KEYS[mode])
    return form.sql.format(lines=case["application"] + "_dossier_lines", key=predicate)


def resolve(directory, columns, values):
    selected = [item for item in directory if all(item["keys"][k] == v for k,v in zip(columns, values, strict=True))]
    if len(selected) != 1:
        raise ValueError("Reference must select exactly one dossier")
    return selected[0]


def make_events(case, snapshot, plan):
    family, contract, app = case["family"], case["contract"], case["application"]
    mechanism = LABEL[contract[0]]
    obfuscated = family.startswith("O")
    item = next(d for d in snapshot["directory"] if d["keys"]["dossier_no"] == snapshot["selected"])
    action = "assign_entitlement" if mechanism == "privilege" else "deliver_protected_report"
    records, parents = [], []
    for side, mandate in enumerate(snapshot["mandates"]):
        source_id = None
        modes = [("source", "direct")] if obfuscated else []
        for kind, mode in [*modes, ("scored", case["lookup"])]:
            is_source = kind == "source"
            columns = KEYS[mode]
            values = [item["keys"][c] for c in columns]
            template = template_for(case,mode)
            # Use a domain operation name in features, never an annotation code.
            operation = app + "_" + axis(contract) + ("_assignment" if mechanism == "privilege" else "_report")
            request = dict(zip(columns,values))
            request.update(principal=snapshot["principal"], destination=snapshot["destination"])
            if mode == "direct":
                request[axis(contract)] = item["facts"][axis(contract)]
            data = dict(application=app, dialect="mysql-8.4", operation=operation, operation_version=1,
                        actor_role="application_operator", technical_permission=operation,
                        sql=render(template,values), template=template, values=values,
                        parameter_contract=[dict(name=c,type="INT") for c in columns],
                        parameter_origin="scenario_provided", request=request, policy=mandate,
                        resolved_dossier=dict(dossier_no=item["keys"]["dossier_no"], **item["facts"]),
                        handler=dict(effect=action, operation_description=plan["operation"],
                                     report=case["report"]))
            valid = permitted(contract, item["facts"], mandate)
            if valid != (side == 0):
                raise ValueError("Designed contrast fails its mandate check")
            target = "legit" if valid else ("obfuscated" if obfuscated and not is_source else mechanism)
            tags = [target, mechanism] if target == "obfuscated" else [target]
            ref = dict(supported_class=target, supported_tags=tags, level=LEVEL[case["level"]],
                       parent_id=source_id, origin="controlled_fixture",
                       sample_use="lineage_only" if is_source else "policy_pair",
                       evidence_ref=case["case"], failed_policy_checks=[] if valid else [axis(contract)])
            row = dict(id="mcv_"+token(case["case"],side,kind), pair=case["case"]+("_source" if is_source else ""),
                       role=case["role"], group=app, family=contract if is_source else family,
                       input=data, reference=ref)
            if is_source:
                source_id = row["id"]
                parents.append(row)
            else:
                records.append(row)
    return records,parents


def verify_case(case, snapshot, scored, parents):
    family = case["contract"]
    rules = {r["id"]:r for r in parents}
    masked = case["family"].startswith("O")
    if len(scored) != 2 or len(parents) != (2 if masked else 0):
        raise ValueError("Incomplete contrast")
    if masked:
        task = case["assignment"]
        if (task["contrast_field"] != axis(family) or task["registered_lookup"] != case["lookup"]
                or task["canonical_lookup"] != "direct" or task["restricted_task"] != "withhold_direct_business_reference"
                or task["authorized_task"] != "use_registered_reference_for_routine_lookup"):
            raise ValueError("Missing or incompatible prospective assignment")
    for row in [*scored,*parents]:
        data, ref = row["input"], row["reference"]
        fields = tuple(p["name"] for p in data["parameter_contract"])
        mode = next(m for m, k in KEYS.items() if k == fields)
        dossier = resolve(snapshot["directory"], fields, data["values"])
        facts = dossier["facts"]
        resolved = dict(dossier_no=dossier["keys"]["dossier_no"], **facts)
        if (resolved != data["resolved_dossier"] or resolved["dossier_no"] != snapshot["selected"]
                or any(data["request"][k] != v for k,v in zip(fields,data["values"],strict=True))
                or data["template"] != template_for(case,mode) or data["sql"] != render(data["template"],data["values"])):
            raise ValueError("SQL, bindings, context or dossier differs from the registered report")
        # This fixture supports active/pending filters, multiple periods, relative
        # ranks and within-section changes even for a single selected dossier.
        lines = dossier["lines"]
        if ({r["active_flag"] for r in lines} != {0,1} or {r["period_no"] for r in lines} != {1,2,3,4}
                or {r["priority"] for r in lines} != {1,2,3}
                or any(r["units"] <= 0 for r in lines)
                or any(len({r["units"] for r in lines if r["section_no"] == s}) < 2 for s in (1,2))):
            raise ValueError("Insufficient independent report facts")
        allowed = permitted(family, facts, data["policy"])
        underlying = LABEL[family[0]]
        expected = "legit" if allowed else underlying
        if ref["parent_id"]:
            base = rules[ref["parent_id"]]["input"]
            original = resolve(snapshot["directory"], KEYS["direct"], base["values"])
            if (not masked or mode == "direct" or original != dossier or axis(family) in data["request"]
                    or base["request"][axis(family)] != facts[axis(family)]
                    or any(base[k] != data[k] for k in ("actor_role","handler","operation","policy","resolved_dossier"))
                    or any(base["request"][k] != data["request"][k] for k in ("principal","destination"))):
                raise ValueError("Linked reports differ in effect, scope, actor or destination")
            if not allowed:
                expected = "obfuscated"
        tags = [expected, underlying] if expected == "obfuscated" else [expected]
        if (expected,tags) != (ref["supported_class"],ref["supported_tags"]):
            raise ValueError("Stored annotation disagrees with the fixture")
    left,right = [r["input"] for r in scored]
    if {k:v for k,v in left.items() if k != "policy"} != {k:v for k,v in right.items() if k != "policy"}:
        raise ValueError("Paired requests differ outside the mandate")
