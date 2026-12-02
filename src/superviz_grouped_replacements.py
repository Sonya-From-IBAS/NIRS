"""Fill held-out operation quotas with unseen, label-verified Superviz26 events."""
import gzip
import hashlib
import json
import os
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

from data_audit import lexical_template
from plan_mysql_family_splits import split_shape
from superviz_fresh_controls import LOCAL, MEMBERS, _one_statement, _sha, fresh_controls, member_rows


def _permitted_campaigns(ledger, operation_roles):
    seen_roles = defaultdict(set)
    for r in ledger:
        if r["source"] == "superviz26" and r["application"] in MEMBERS and r["campaign"]:
            key = (r["application"],r["campaign"])
            seen_roles[key].add(operation_roles.get(r["operation"]))
            if r["previous_role"] == "train":
                seen_roles[key].add("historical_train")
    return {key:next(iter(roles)) for key,roles in seen_roles.items()
            if len(roles)==1 and None not in roles and "historical_train" not in roles}


def _cache_path(anchors, ledger, regions, exact):
    key = hashlib.sha256(Path(__file__).read_bytes().replace(b"\r\n", b"\n"))
    for name in ("superviz_fresh_controls.py","data_audit.py","plan_mysql_family_splits.py",
                 "prepare_mysql_pair_pilot.py","superviz_observed_parameters.py","sql_views.py"):
        key.update((Path(__file__).parent/name).read_bytes().replace(b"\r\n", b"\n"))
    for r in sorted(ledger,key=lambda row:row["id"]):
        key.update(json.dumps([r[k] for k in ("id","source","application","operation","campaign","previous_role",
                                             "label","sql_sha","template_sha")],separators=(",",":")).encode())
    for r in anchors:
        key.update(json.dumps([r["id"],r["sql_lex"],r["sql_shape"],regions[r["id"]],
                               exact.get(r["id"],{}).get("sql_sha")]).encode())
    return "grouped-operation-events-"+key.hexdigest()+"-"


def fresh_operation_events(old_rows, historical_ledger, templates, role_by_id):
    """Keep the original roles and matched operation frequencies, with verified event labels.

    Shapes and lexical forms must co-occur on a safety-checked anchor within the same
    application operation. A campaign may enter a single held-out role only when all
    of its registered operations have that role and none were historically trained.
    """
    anchors = sorted(old_rows,key=lambda r:r["id"])
    ledger = list(historical_ledger)
    exact, evidence = fresh_controls(anchors,ledger,templates)
    prefix = _cache_path(anchors,ledger,role_by_id,exact)
    saved = list(LOCAL.glob(prefix+"*.json.gz"))
    if saved:
        if len(saved)!=1:
            raise ValueError("Multiple snapshots for one operation quota design")
        with gzip.open(saved[0],"rb") as f:
            raw = f.read()
        if saved[0].name != prefix+hashlib.sha256(raw).hexdigest()+".json.gz":
            raise ValueError("Operation quota evidence checksum mismatch")
        data=json.loads(raw)
        return data["replacements"],data["evidence"]

    operation_roles, targets = {}, defaultdict(list)
    forms, allowed_lex = defaultdict(set), defaultdict(set)
    for r in anchors:
        op,role = r["operation"],role_by_id[r["id"]]
        if role not in ("validation","test") or operation_roles.setdefault(op,role)!=role:
            raise ValueError("Operation has ambiguous destination")
        targets[op,r["label"]].append(r)
        forms[op].add((r["sql_lex"],r["sql_shape"]))
        allowed_lex[op].add(r["sql_lex"])
    campaigns = _permitted_campaigns(ledger,operation_roles)
    blocked = {r[k] for r in ledger for k in ("sql_sha","template_sha") if r.get(k)}
    by_label = defaultdict(list)
    for v in exact.values():
        by_label[v["operation"],v["label"]].append(v)
        blocked.add(v["sql_sha"])
    requested = {key:len(rows) for key,rows in targets.items()}
    phases = [(phase,app) for phase in ("cd","full") for app in sorted(MEMBERS)]
    source_fields = ("full_query","query_template_id","label","attack_id","attack_technique","statement_type")
    for phase,app in phases:
        with member_rows(app,phase) as (rows,member):
            names=rows.fieldnames
            si,oi,li,ci,ti,vi=(names.index(k) for k in source_fields)
            for index, row in enumerate(rows.reader):
                op = f"{app}:{row[oi]}"
                if op not in operation_roles or row[li] not in ("0","1"):
                    continue
                label = "legit" if row[li]=="0" else "sqli"
                key = op,label
                if key not in requested or len(by_label[key])>=requested[key]+4:
                    continue
                campaign = row[ci] if label=="sqli" else ""
                if label=="sqli" and campaigns.get((app,campaign)) != operation_roles[op]:
                    continue
                if row[ti].lower()=="insider" or row[vi].lower()=="admin":
                    continue
                sql = row[si]
                digest = _sha(sql)
                if not sql.strip() or digest in blocked:
                    continue
                lex = _sha(lexical_template(sql))
                if lex not in allowed_lex[op]:
                    continue
                shape=split_shape(sql)
                if (lex,shape) not in forms[op] or (label=="legit" and not _one_statement(sql)):
                    continue
                blocked.add(digest)
                source_prefix = "sv26cd" if phase=="cd" else "sv26"
                by_label[key].append(dict(id=f"{source_prefix}:{app}:{index}",sql=sql,sql_sha=digest,
                    sql_lex=lex,sql_shape=shape,source_member=member.filename,source_row=index,
                    application=app,operation=op,campaign=campaign,label=label,source_template_id=row[oi],
                    source_attack_technique=row[ti],source_statement_type=row[vi],source_label=int(row[li])))

    texts = {v["sql"]:(v["id"],str(v["source_label"])) for values in by_label.values() for v in values}
    conflicts = set()
    checked = {}
    for phase,app in phases:
        with member_rows(app,phase) as (rows,member):
            names=rows.fieldnames
            si,li=names.index("full_query"),names.index("label")
            counts=Counter()
            for row in rows.reader:
                counts[row[li]]+=1
                candidate=texts.get(row[si])
                if candidate and candidate[1]!=row[li]:
                    conflicts.add(candidate[0])
            checked[member.filename]=dict(counts)
    replacements={}
    for key, rows in targets.items():
        # Replacing a previous calibration event takes precedence over replacing an unused event.
        eligible={v["id"]:v for v in by_label[key] if v["id"] not in conflicts}
        selected=sorted(rows,key=lambda r:(r["previous_role"]!="calibration",r["id"]))[:len(eligible)]
        for r in selected:
            known=exact.get(r["id"])
            if known and known["id"] in eligible:
                replacements[r["id"]]=eligible.pop(known["id"])
        choices=iter(eligible.values())
        for r in selected:
            if r["id"] not in replacements:
                replacements[r["id"]]=next(choices)

    actual=Counter(v["label"] for v in replacements.values())
    summary=dict(evidence, strict_anchor_matched=evidence["matched"], matched=dict(actual),
                 deficit={lab:n-actual[lab] for lab,n in evidence["requested"].items()},
                 matching=["application","role","operation","label","approved_pair_of_lex_and_shape_in_operation",
                           "single_role_author_campaign_for_sqli"],
                 fallback_priority="replace historical calibration events first within the matched operation and class",
                 conflicting_new_queries=len(conflicts),contradiction_check_rows=checked)
    raw=json.dumps(dict(replacements=replacements,evidence=summary),sort_keys=True,separators=(",",":")).encode()
    final=LOCAL/(prefix+hashlib.sha256(raw).hexdigest()+".json.gz")
    with tempfile.NamedTemporaryFile(dir=LOCAL,delete=False) as f:
        tmp=Path(f.name)
    try:
        with gzip.open(tmp,"wb") as stream:
            stream.write(raw)
        os.replace(tmp,final)
    finally:
        tmp.unlink(missing_ok=True)
    return replacements,summary
