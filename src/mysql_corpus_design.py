"""Freeze application, report, binding and intent assignments before labelling events."""
import csv
import gzip
import hashlib
import io
import json
from collections import Counter
from pathlib import Path
from random import Random

from mysql_corpus_forms import FORMS, KEYS
from mysql_corpus_policy import axis
from plan_mysql_family_splits import LEVELS, PILOT, load_plan, read_lines
from prepare_mysql_first_batch import accepted_training_rows, load_json


ROOT = PILOT.parent
OLD = ROOT / "mysql_batch03"
OUT = ROOT / "mysql_corpus_v1"
ROLES = ("train", "validation", "test")
LEVEL = dict(zip(("easy", "medium", "hard"), LEVELS))
LABEL = {"P": "privilege", "E": "exfiltration", "O": "obfuscated"}
# Preserve the components found before generation. Report grammars belong to
# one group each, so a shared report cannot merge all training applications.
POOLS = {
    "case_review": (0, 1), "duty_registry": (2, 3), "project_office": (2, 3),
    "field_laboratory": (4,), "museum_loans": (4,), "warehouse_dispatch": (5,),
    "restoration_workshop": (0, 1), "quality_office": (2,),
    "publication_office": (0, 1), "service_registry": (2,),
}


def digest(value):
    return hashlib.sha256(value).hexdigest()


def token(*parts):
    return digest("/".join(map(str, parts)).encode())[:24]


def pack(rows):
    data = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=data, mtime=0) as stream:
        for row in rows:
            stream.write((json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n").encode())
    return data.getvalue()


def read_gz(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def legacy():
    admitted = {r["id"]:r for r in accepted_training_rows(OLD, include_tags=True)}
    manifest = load_json(OLD / "manifest.json")
    raw = {r["id"]:r for source in manifest["observation_sources"] for r in read_lines(ROOT/source)}
    ledger = csv_rows(OLD / "training_membership.csv")
    rows = []
    for member in ledger:
        row = dict(raw[member["id"]], role="train", family=member["family"], component=member["component"])
        ref = row["reference"].copy()
        # Preserve the source reference separately from admission in the release.
        ref["supported_tags"] = admitted[row["id"]]["supported_tags"]
        rows.append(dict(row, reference=ref))
    return rows


def quota_plan():
    plans = load_plan()
    parents = {}
    for entry in csv_rows(OLD / "masking_partitions.csv"):
        family, parent = entry["masking_family"], entry["parent_family"]
        parents[family] = parent
        p = dict(plans[parent])
        for level in LEVEL:
            bonus = (family,level) in {("O01","easy"),("O02","medium"),("O07","medium"),("O06","hard")}
            p[level] = 29 + int(bonus) if p["role"] == "train" else 25
        plans[family] = p
    return plans, parents


def design_rows():
    plans, parents = quota_plan()
    previous = Counter((r["family"], r["reference"]["level"]) for r in legacy()
                       if r["reference"]["supported_class"] != "legit")
    output = {role:[] for role in ROLES}
    usage = Counter()
    for family, plan in sorted(plans.items()):
        role = plan["role"]
        if role not in ROLES:
            continue
        apps = plan["applications"].split(",")
        for level, title in LEVEL.items():
            quota = int(plan[level])
            parent = parents.get(family, family)
            for i in range(previous[family,title], quota):
                case = token("application-study-v1", family, level, i)
                rng = Random(case)
                app = apps[(i + int(token(family, level)[:6],16)) % len(apps)]
                pool = [FORMS[role,level][j].name for j in POOLS[app]]
                form = min(pool, key=lambda f:(usage[family[0], f], token(case, f)))
                usage[family[0],form] += 1
                modes = list(KEYS)[1:] if family in parents else list(KEYS)
                mode = rng.choice(modes)
                row = dict(case=case, family=family, contract=parent, application=app, level=level,
                           role=role, report=form, lookup=mode, seed=token("snapshot", case))
                if family in parents:
                    row["assignment"] = dict(contrast_field=axis(parent), registered_lookup=mode,
                        canonical_lookup="direct", restricted_task="withhold_direct_business_reference",
                        authorized_task="use_registered_reference_for_routine_lookup")
                output[role].append(row)
    return output


def freeze(directory=OUT):
    design = directory / "design"
    design.mkdir(parents=True, exist_ok=True)
    files = {f"{role}.jsonl.gz":pack(rows) for role,rows in design_rows().items()}
    hashes = {name:digest(data) for name,data in files.items()}
    files["sha256.json"] = (json.dumps(hashes, indent=2) + "\n").encode()
    for name,data in files.items():
        path = design/name
        if path.exists() and path.read_bytes() != data:
            raise ValueError(f"Existing frozen design differs: {name}")
    for name,data in files.items():
        path = design/name
        if not path.exists():
            path.write_bytes(data)
    return hashes


if __name__ == "__main__":
    print(json.dumps(freeze(), indent=2))
