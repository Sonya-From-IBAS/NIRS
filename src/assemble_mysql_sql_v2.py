"""Assemble the SQL-only release from frozen sources. Corpus texts are inert data."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

from mysql_release_features import extract_features
from review_mysql_sql_labels import RELEASES, read_votes
from storage import ROOT, Storage
from superviz_observed_parameters import KEYWORDS, SQL_TOKENS

sys.path.insert(0, str(ROOT))
from data.authored_mysql.privilege.audit import action

AUTHORED = ROOT / "data" / "authored_mysql"
LOCAL = ROOT / ".local" / "mysql_sql_only_v2"
REVIEW = ROOT / "results" / "mysql_sql_only_v2_transfer" / "obfuscation_review.json"
SPLITS = {"train": "train", "validation": "validation", "test": "diagnostic"}


def digest(text):
    return sha256(text.encode("utf-8")).hexdigest()


def lines(path):
    with path.open(encoding="utf-8-sig") as file:
        for line in file:
            yield json.loads(line)


def normalized_key(sql):
    parts = []
    for token in SQL_TOKENS.finditer(sql):
        kind, value = token.lastgroup, token.group()
        if kind in {"space", "line_comment", "block_comment"}:
            continue
        if kind == "word" and value.upper() in KEYWORDS:
            value = value.upper()
        parts.append((kind, value))
    if parts and parts[-1] == ("operator", ";"):
        parts.pop()
    return digest(json.dumps(parts, ensure_ascii=False))


def set_groups(rows, source):
    """Keep transitive components together, including operations with multiple keys."""
    parent = {}

    def root(key):
        parent.setdefault(key, key)
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    for row in rows:
        first, *rest = row["_keys"]
        for key in rest:
            a, b = root(first), root(key)
            parent[max(a, b)] = min(a, b)
    for row in rows:
        row["group_id"] = source + "/" + digest(root(row.pop("_keys")[0]))


def authored_rows(corpus, deferred):
    directory = AUTHORED / corpus
    meta = {r["record_id"]: r for r in lines(directory / "lineage.jsonl")}
    pairs = defaultdict(list)
    for part, split in SPLITS.items():
        for raw in lines(directory / (part + ".jsonl")):
            key = raw["record_id"]
            info = meta[key]
            if split != SPLITS[info["split"]] or digest(raw["sql"]) != key:
                raise ValueError(f"Unmatched source location: {key}")
            evidence = {k: info[k] for k in ("pair_id", "scenario", "source_file", "source_line")}
            label = raw.get("sql_class", "legit")
            bit = None
            if corpus == "obfuscated":
                bit = bool(raw["obfuscated"])
                evidence.update(authored_obfuscated=bit, action="benign by paired task definition",
                                domain=info["domain"], family=info["family"])
                if key in deferred:
                    evidence["auxiliary_review"] = deferred[key]
                    bit = None
            elif corpus == "privilege":
                evidence["basis"] = info["basis"]
            else:
                evidence.update(domain=info["domain"], family=info["family"], basis=info["evidence"])
            row = dict(sql_sha256=key, sql_text=raw["sql"], source="authored_" + corpus,
                       source_id=key, sql_class=label, obfuscated=bit, split=split, evidence=evidence)
            pairs[info["pair_id"]].append(row)
    rows = []
    for pair, members in pairs.items():
        if len(members) != 2 or len({r["split"] for r in members}) != 1:
            raise ValueError(f"Non-intact pair: {pair}")
        keys = ["pair/" + pair]
        if corpus == "privilege":
            positive = next(r for r in members if r["sql_class"] == "privilege")
            op = action(positive["sql_text"])
            keys.extend(["role/" + name for name, _ in op.roles] if op.roles else ["schema/" + op.object[0]])
        else:
            for entry in members:
                info = meta[entry["sql_sha256"]]
                keys.append("domain/" + info["domain"])
                if corpus == "exfiltration":
                    keys.append("fixture/" + info["fixture_id"])
                else:
                    keys.extend(["relation/" + info["table"], "family/" + info["scenario"] + "/" + info["family"]])
            if corpus == "obfuscated":
                shapes = sorted(meta[r["sql_sha256"]]["shape_id"] for r in members)
                keys.append("pair-shapes/" + digest("/".join(shapes)))
        for row in members:
            row["_keys"] = keys
            rows.append(row)
    if len(meta) != len(rows) or len(pairs) != 2000:
        raise ValueError(f"Incomplete authored release: {corpus}")
    set_groups(rows, corpus)
    return rows


def public_rows():
    votes = read_votes()
    with Storage().connect() as conn:
        conn.execute("SET TRANSACTION READ ONLY")
        records = conn.execute("""
            SELECT m.record_id, m.sql_text, m.sql_class, r.sql_sha256, r.domain, r.operation_id,
                   r.source_id, r.target_basis, r.metadata->>'component' AS component,
                   d.cohort, d.release_id, d.disposition, o.template_sql, v.sql_basis
            FROM nirs.mysql_sql_model_input m
            JOIN nirs.mysql_sql_verified_labels v USING (record_id)
            JOIN nirs.mysql_sql_disposition d USING (record_id)
            JOIN nirs.mysql_records r USING (release_id,record_id)
            JOIN nirs.mysql_operations o USING (release_id,operation_id)
            WHERE d.release_id = ANY(%s) AND d.cohort IN ('open_superviz','train_superviz')
            ORDER BY m.record_id COLLATE "C"
        """, (list(RELEASES),)).fetchall()
    result = []
    for r in records:
        key, label = r["sql_sha256"], r["sql_class"]
        if (key != digest(r["sql_text"]) or r["disposition"] != "candidate" or r["target_basis"] != "author_campaign"
                or not r["source_id"].startswith("superviz26:") or not r["component"]
                or votes[key]["a"]["label"] != label or votes[key]["b"]["label"] != label):
            raise ValueError(f"Unverified Superviz26 event: {key}")
        template = normalized_key(r["template_sql"])
        evidence = dict(release=r["release_id"], domain=r["domain"], operation=r["operation_id"],
                        source_version=r["source_id"], original_cohort=r["cohort"], basis=r["sql_basis"],
                        template_fingerprint=template, template_sha256=digest(r["template_sql"]),
                        archived_component=r["component"])
        result.append(dict(sql_sha256=key, sql_text=r["sql_text"], sql_class=label, obfuscated=None,
                           source="superviz26", source_id=r["record_id"], evidence=evidence,
                           split="train" if r["cohort"] == "train_superviz" else "validation",
                           _keys=["component/" + r["component"], "operation/" + r["operation_id"], "template/" + template]))
    if Counter(r["sql_class"] for r in result) != {"legit": 834, "sqli": 269}:
        raise ValueError("Approved Superviz26 selection differs from the accepted development release")
    set_groups(result, "superviz26")
    # These four historical open components have already been studied. Keep the
    # first half by stable component key in validation and reserve the rest for
    # open diagnosis so both evaluation partitions cover the four main classes.
    open_groups = sorted({r["group_id"] for r in result if r["split"] == "validation"})
    if len(open_groups) != 4:
        raise ValueError("The fixed Superviz26 open components changed")
    diagnostics = set(open_groups[2:])
    for row in result:
        if row["split"] == "validation" and row["group_id"] in diagnostics:
            row["split"] = "diagnostic"
    return result


def assemble(output, controls):
    deferred = json.loads(REVIEW.read_text(encoding="utf-8"))
    rows = public_rows()
    for corpus in ("privilege", "exfiltration", "obfuscated"):
        rows.extend(authored_rows(corpus, deferred))
    if not set(deferred) <= {r["sql_sha256"] for r in rows if "auxiliary_review" in r["evidence"]}:
        raise ValueError("Reviewed hashes not present in the authored obfuscation release")
    public = [r["evidence"] for r in rows if r["source"] == "superviz26"]
    public_domains = {e["domain"].casefold() for e in public}
    public_templates = {e["template_sha256"] for e in public}
    for path in controls:
        for row in lines(path):
            if row["split"] != "transfer" or digest(row["sql_text"]) != row["sql_sha256"]:
                raise ValueError(f"Unverified transfer row in {path}")
            if row["source"] == "superviz26_app_holdout":
                evidence = row["evidence"]
                if evidence["application"].casefold() in public_domains or evidence["template_sha256"] in public_templates:
                    raise ValueError("Held-out source application or operation template is present in development")
            rows.append(row)
    normalized, groups = set(), {}
    coverage = defaultdict(Counter)
    for row in rows:
        key = normalized_key(row["sql_text"])
        if key in normalized:
            raise ValueError("Duplicate normalized SQL: " + row["sql_sha256"])
        normalized.add(key)
        if groups.setdefault(row["group_id"], row["split"]) != row["split"]:
            raise ValueError("Component crosses partitions: " + row["group_id"])
        row["features"] = extract_features(row["sql_text"])
        coverage[row["source"] + "/" + row["sql_class"]][row["features"]["qa_parse_status"]] += 1
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n", dir=output.parent, delete=False) as file:
        tmp = Path(file.name)
    try:
        with tmp.open("w", encoding="utf-8", newline="\n") as file:
            for row in sorted(rows, key=lambda r: r["sql_sha256"]):
                file.write(json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n")
        tmp.replace(output)
    finally:
        tmp.unlink(missing_ok=True)
    return {"rows": len(rows), "normalized_sql": len(normalized), "groups": len(groups),
            "parse_status_by_source_and_class": dict(coverage)}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, default=LOCAL / "bundle.jsonl")
    cli.add_argument("--transfer", type=Path, action="append", default=[])
    args = cli.parse_args()
    print(json.dumps(assemble(args.output, args.transfer), indent=2))
