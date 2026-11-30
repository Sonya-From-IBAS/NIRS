"""Fit-free context relationships computed only from fields visible before a decision."""
import json
from collections import defaultdict
from itertools import product

from mysql_corpus_design import OUT, ROLES, digest, load_json, pack, read_gz


def numeric_paths(value, prefix, result):
    if isinstance(value,dict):
        for key,item in value.items():
            numeric_paths(item, prefix+"."+key, result)
    elif isinstance(value,list):
        for item in value:
            numeric_paths(item, prefix, result)
    elif type(value) in (int,bool):
        result[prefix].append(int(value))


def ordered_field(name):
    return any(s in name for s in ("day","as_of","valid_","through","until","version",
                                    "signed_on","delegat","quorum","release_day"))


def relationships(data):
    observed, policy = defaultdict(list), defaultdict(list)
    for key in ("request","resolved_card","resolved_dossier"):
        numeric_paths(data.get(key,{}), key, observed)
    numeric_paths(data["policy"],"policy",policy)
    result = {}
    for name, vals in policy.items():
        result[name+".distinct"] = len(set(vals))
    for (a,xs),(b,ys) in product(observed.items(),policy.items()):
        key = a+"|"+b
        result[key+".equal_count"] = sum(x==y for x,y in product(xs,ys))
        if ordered_field(a) and ordered_field(b):
            differences = [x-y for x,y in product(xs,ys)]
            result[key+".min_delta"] = min(differences)
            result[key+".max_delta"] = max(differences)
    # Distinct eligible signers is an observable relationship in a signed record.
    # Build the same set-overlap primitive for every pair of policy fields.
    paths = sorted(policy)
    for i,a in enumerate(paths):
        for b in paths[i+1:]:
            result[a+"|"+b+".intersection"] = len(set(policy[a]) & set(policy[b]))
    return result


def build_context(directory=OUT):
    base = load_json(directory/"manifest.json")
    hashes, summary, artifacts = {}, {}, {}
    for role in ROLES:
        source = role+"/observations.jsonl.gz"
        if digest((directory/source).read_bytes())!=base["sha256"][source]:
            raise ValueError(f"Unpinned input for {role}")
        pairs = defaultdict(list)
        rows = []
        for r in read_gz(directory/source):
            ctx = relationships(r["input"])
            rows.append(dict(id=r["id"],values=ctx))
            pairs[r["pair"]].append(ctx)
        if any(len(v)!=2 for v in pairs.values()):
            raise ValueError("Incomplete contrast in feature audit")
        same = sum(left==right for left,right in pairs.values())
        summary[role] = dict(rows=len(rows), pairs=len(pairs), different=len(pairs)-same, identical=same)
        name=role+"/context_features.jsonl.gz"
        artifacts[name] = pack(rows)
        hashes[name] = digest(artifacts[name])
    report = dict(version="mysql-corpus-context-v1", corpus_manifest_sha256=digest((directory/"manifest.json").read_bytes()),
                  sha256=hashes, pair_contrasts=summary)
    artifacts["feature_manifest.json"] = (json.dumps(report,indent=2,sort_keys=True)+"\n").encode()
    for name,data in artifacts.items():
        path=directory/name
        if path.exists() and path.read_bytes()!=data:
            raise ValueError(f"Existing feature release differs: {name}")
    for name,data in artifacts.items():
        path=directory/name
        if not path.exists():
            path.write_bytes(data)
    return report


if __name__=="__main__":
    print(json.dumps(build_context()["pair_contrasts"],indent=2))
