"""Build and validate the versioned contextual MySQL corpus without executing SQL."""
import argparse
import json
import os
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from data_audit import lexical_template
from mysql_corpus_design import (LABEL, LEVEL, OLD, OUT, ROLES, ROOT, csv_rows, digest, legacy,
                                 load_json, pack, quota_plan, read_gz, read_lines, token)
from mysql_corpus_events import fixture, make_events, verify_case
from plan_mysql_family_splits import PILOT, connected_groups, split_shape
from prepare_mysql_batch03 import previous_matches
from prepare_mysql_pair_pilot import render
from sql_views import lex, structural_signals


DESIGN_HASHES = {"train":"c6e5114de05ed11687ef940ec57035d121ba59f4fe58564f6506c4195fcc3b34",
                 "validation":"239a1b8d3c5a9748b453d35353e5e916c1cd5f44da1513505adfaa92dd698104",
                 "test":"b8a06d06ea188a117f7334418a7562b5b16909242f4a09f0796f784771e106bc"}
RESULTS = ROOT.parents[1] / "results"


def design(role, directory=OUT):
    p = directory / "design" / (role+".jsonl.gz")
    if digest(p.read_bytes()) != DESIGN_HASHES[role]:
        raise ValueError(f"Unregistered design for {role}")
    return read_gz(p)


def construct(case, plans):
    snap = fixture(case)
    obs, parents = make_events(case,snap,plans[case["contract"]])
    verify_case(case,snap,obs,parents)
    return obs, parents, snap


def preflights(cases, plans):
    results = {}
    for masked, name in [(False,"policy"),(True,"masking")]:
        candidates = sorted((r for r in cases if r["family"].startswith("O") == masked),
                            key=lambda r:token("preflight", r["case"]))[:64]
        for case in candidates:
            construct(case, plans)
        results[name] = dict(pairs=len(candidates), role="train", family_blocks=dict(Counter(
            r["family"][0] for r in candidates)), report_forms=len({r["report"] for r in candidates}))
    return results


def legacy_parents():
    families = {r[k]:r["parent_family"] for r in csv_rows(OLD/"masking_evidence.csv")
                for k in ("allowed_parent","denied_parent")}
    return [dict(r,role="train",family=families[r["id"]]) for r in read_lines(OLD/"masking_parents.jsonl")]


def split_entry(r):
    x, ref = r["input"], r["reference"]
    return dict(id=r["id"],role=r["role"],family=r["family"],pair=r["pair"],group=r["group"],
                application=x["application"], operation=x["operation"], parent_id=ref.get("parent_id"),
                label=ref["supported_class"], template=x["template"], base_template=x["template"], sql=x["sql"])


@lru_cache(maxsize=16384)
def sql_signature(sql):
    return digest(sql.encode()), lexical_template(sql), split_shape(sql)


def check_external(rows, components):
    matches, merged = previous_matches(rows, components)
    role_of_component = {}
    for row in rows:
        group = merged[row["id"]]
        if role_of_component.setdefault(group,row["role"]) != row["role"]:
            raise ValueError("Historical link crosses partitions")
    for match in matches:
        if role_of_component[match["batch_component"]] != "train":
            raise ValueError("Closed family links to an opened historical group")
    library = RESULTS/"mysql_external_pilot"
    opened = csv_rows(library/"bookstore_members.csv")
    reserved = csv_rows(RESULTS/"mysql_admission/independent/candidate_ids.csv")
    protected = {r["rendered_sql_sha256"] for r in opened} | {r["sql_sha"] for r in reserved}
    external_app = load_json(library/"summary.json")
    external_shapes = {sql_signature(external_app[key])[2] for key in ("controlled_prepared_template","controlled_detector_template")}
    reserved_ids = {r["id"] for r in reserved}
    for r in rows:
        if r["id"] in reserved_ids:
            raise ValueError("Reserved ID reused")
        for k in ("template","sql"):
            raw, _, shape = sql_signature(r["input"][k])
            if raw in protected or shape in external_shapes:
                raise ValueError("Shared external SQL or Bookstore template shape")
    return merged, dict(historical_component_matches=matches, closed_historical_matches=0,
                        bookstore_rows=len(opened), reserved_external_ids=len(reserved), reserved_exact_matches=0)


def check_release(scored, parents, plans):
    all_rows = scored + parents
    passports = {p["id"]:p for p in load_json(PILOT/"passports.json")}
    components = connected_groups([split_entry(r) for r in all_rows],plans,passports)
    components, external = check_external(all_rows,components)
    observations = set()
    for r in all_rows:
        x = r["input"]
        if (x["dialect"] != "mysql-8.4" or render(x["template"],x["values"]) != x["sql"]
                or len(x["values"]) != len(x["parameter_contract"])):
            raise ValueError("Unexpected dialect or binding")
        key = json.dumps(x, sort_keys=True)
        if key in observations:
            raise ValueError("Duplicate observable event")
        observations.add(key)
        r["component"] = components[r["id"]]
    classes, groups, quotas, shapes, train_shapes, reports, controls = (defaultdict(Counter) for _ in range(7))
    mechanisms = Counter()
    for r in scored:
        ref, role = r["reference"], r["role"]
        label = ref["supported_class"]
        classes[role][label] += 1
        groups[role][r["component"]] += 1
        if label == "legit":
            controls[role][r["family"]] += 1
            continue
        quotas[r["family"]][ref["level"]] += 1
        shape = sql_signature(r["input"]["template"])[2]
        shapes[label][shape] += 1
        if role == "train":
            train_shapes[label][shape] += 1
        if "handler" in r["input"]:
            reports[label][r["input"]["handler"]["report"]] += 1
        if label == "obfuscated":
            underlying, = set(ref["supported_tags"]) - {"obfuscated"}
            mechanisms[underlying] += 1
    for r in ROLES:
        n = 700 if r=="train" else 150
        if classes[r] != {"legit":n*3, **dict.fromkeys(LABEL.values(),n)}:
            raise ValueError(f"Class counts differ in {r}")
    for family, spec in plans.items():
        expected = {ru:int(spec[en]) for en,ru in LEVEL.items() if int(spec[en])}
        if quotas[family] != expected or controls[spec["role"]][family] != sum(expected.values()):
            raise ValueError(f"Family or complexity count differs for {family}")
    if mechanisms != {"privilege":500,"exfiltration":500} or len(parents)!=2000:
        raise ValueError("Unbalanced or incomplete masking ancestry")
    for label in LABEL.values():
        if (len(shapes[label])<20 or len(train_shapes[label])<15 or max(shapes[label].values())>100
                or len(reports[label])<20 or max(reports[label].values())>100):
            raise ValueError(f"Insufficient report diversity for {label}")
    by_label_components = {lab:len({r["component"] for r in scored
                          if r["role"]=="train" and r["reference"]["supported_class"]==lab}) for lab in classes["train"]}
    if min(by_label_components.values()) < 2:
        raise ValueError("Training classes cannot be split by independent components")
    return dict(rows_by_class=dict(classes), pairs_by_family_and_level={f:v for f,v in quotas.items() if v},
                forms={label:dict(masked_shapes=len(shapes[label]),train_shapes=len(train_shapes[label]),
                       max_pairs_per_shape=max(shapes[label].values()),new_reports=len(reports[label]),
                       max_pairs_per_new_report=max(reports[label].values())) for label in LABEL.values()},
                components_by_role={r:len(c) for r,c in groups.items()}, train_components_by_class=by_label_components,
                masking_underlying_classes=mechanisms, exact_observable_duplicates=0, cross_partition_components=0,
                external=external)


def features(row):
    x = row["input"]
    return dict(id=row["id"], structural=structural_signals(x["template"], list(lex(x["template"]))),
                binding_count=len(x["values"]), integer_bindings=sum(type(v) is int for v in x["values"]))


def publish_file(source, destination):
    # A file moved from a private temporary directory retains its ACL on Windows.
    # Create its replacement in the destination directory to inherit project access.
    temporary = destination.with_name(destination.name + "." + uuid4().hex + ".tmp")
    try:
        with temporary.open("xb") as stream:
            stream.write(source.read_bytes())
        os.replace(temporary,destination)
    finally:
        temporary.unlink(missing_ok=True)


def build(directory=OUT):
    plans, _ = quota_plan()
    cases = {role:design(role,directory) for role in ROLES}
    checks = preflights(cases["train"],plans)
    scored, parents, snapshots = legacy(), legacy_parents(), defaultdict(list)
    old_count = len(scored)
    for role, part in cases.items():
        for case in part:
            new, source, snap = construct(case, plans)
            scored.extend(new)
            parents.extend(source)
            snapshots[role].append(snap)
    summary = check_release(scored, parents, plans)
    manifest = dict(version="mysql-corpus-v1", design_commit="2ac5d7c", design_sha256=DESIGN_HASHES,
                    scored_rows=len(scored), prior_scored=old_count, new_scored=len(scored)-old_count,
                    lineage_only=len(parents), preflights=checks, **summary, sha256={})
    # Validate in memory, stage all outputs, then publish the manifest last.
    with TemporaryDirectory(dir=directory) as tmp:
        staging = Path(tmp)
        for role in ROLES:
            part = sorted((r for r in scored if r["role"]==role), key=lambda r:r["id"])
            artifacts = {"observations":part, "features":map(features,part), "snapshots":snapshots[role],
                         "parents":sorted((r for r in parents if r["role"]==role), key=lambda r:r["id"])}
            (staging/role).mkdir()
            for name,rows in artifacts.items():
                relative = role+"/"+name+".jsonl.gz"
                data = pack(rows)
                (staging/relative).write_bytes(data)
                manifest["sha256"][relative] = digest(data)
        (staging/"manifest.json").write_bytes((json.dumps(manifest,ensure_ascii=False,indent=2,sort_keys=True)+"\n").encode())
        paths = [*manifest["sha256"],"manifest.json"]
        if (directory/"manifest.json").exists():
            if any(not (directory/p).exists() or digest((directory/p).read_bytes())!=digest((staging/p).read_bytes()) for p in paths):
                raise ValueError("Published release differs; use a new version")
        else:
            for p in paths:
                (directory/p).parent.mkdir(exist_ok=True)
                publish_file(staging/p, directory/p)
    return manifest


def load_rows(role="train", directory=OUT):
    if role not in ROLES:
        raise ValueError("Unknown corpus partition")
    path = role+"/observations.jsonl.gz"
    manifest = load_json(directory/"manifest.json")
    if digest((directory/path).read_bytes()) != manifest["sha256"][path]:
        raise ValueError(f"Published observations changed: {role}")
    for r in read_gz(directory/path):
        if r["role"]!=role or r["reference"].get("sample_use")=="lineage_only":
            raise ValueError("Inconsistent corpus membership")
        yield dict(id=r["id"],input=r["input"],group=r["component"],target=r["reference"]["supported_class"],
                   supported_tags=r["reference"]["supported_tags"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight",action="store_true")
    args = parser.parse_args()
    if args.preflight:
        print(json.dumps(preflights(design("train"),quota_plan()[0])))
    else:
        report = build()
        print(json.dumps({key:report[key] for key in ("scored_rows","rows_by_class","components_by_role","forms")}, indent=2))
