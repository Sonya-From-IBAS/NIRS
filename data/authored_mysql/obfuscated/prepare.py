"""Verify and package directly authored MySQL queries for the binary obfuscation pilot."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import random
import re
import sys
from tempfile import TemporaryDirectory

import numpy as np
import sqlglot
from sqlglot import exp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[2]))
from data.authored_mysql.obfuscated import check_boundary as boundary
from data.authored_mysql.obfuscated.scalar_checks import compiler, probe_rows
from data.authored_mysql.privilege.prepare import assign_splits, dump_lines
from data.authored_mysql.privilege.audit import RESERVED

BUILD=[compiler(False),compiler(True)]
SCENARIOS=("text","numeric","display")
BOUNDARY_SCENARIOS=("text","text","numeric","display","numeric","display","text","numeric","display","display")
BOUNDARY_FAMILIES=("normalization","character_order","movement_sign","permuted_index","null_selection",
                   "permuted_index","mask_tail","null_compensation","page_value","cyclic_card")


def digest(text):
    return sha256(text.encode()).hexdigest()


def signature(query, named_literals=False):
    """Keep operator order and repeated references while removing schema, aliases and values."""
    identifiers, literals = {}, {}
    def visit(node):
        if isinstance(node,(exp.Alias,exp.Paren)):
            return visit(node.this)
        if isinstance(node,exp.Column):
            return [identifiers.setdefault(node.name.lower(),f"COL{len(identifiers)}")]
        if isinstance(node,exp.Literal):
            kind = "S" if node.is_string else "N"
            if named_literals:
                return [kind+repr(node.this)]
            value=(kind,node.this)
            return [literals.setdefault(value,kind+str(len(literals)))]
        if isinstance(node,exp.DataType):
            return ["TYPE_"+node.this.value]
        if isinstance(node,exp.Anonymous):
            label = node.name.upper()
        else:
            label = node.key.upper()
        if isinstance(node,exp.Pad):
            label = "LPAD" if node.args["is_left"] else "RPAD"
        elif isinstance(node,exp.Trim):
            label += "_"+str(node.args.get("position") or "BOTH")
        elif isinstance(node,exp.Length):
            label += "_BYTES" if node.args.get("binary") else "_CHARS"
        pieces=[label]
        for child in node.iter_expressions():
            pieces.extend(visit(child))
        return [*pieces,"/"+label]
    tokens=visit(query.expressions[0])
    for key in ("where","group","order"):
        if query.args.get(key):
            tokens.extend(visit(query.args[key]))
    return " ".join(tokens)


def parse(sql):
    statements=sqlglot.parse(sql,read="mysql")
    if len(statements)!=1 or not isinstance(statements[0],exp.Select):
        raise ValueError("expected one SELECT")
    t=statements[0]
    if set(k for k,v in t.args.items() if v)-{"expressions","from_","where","group","order"}:
        raise ValueError("unexpected SELECT clause")
    if len(t.expressions)!=1 or not isinstance(t.expressions[0],exp.Alias):
        raise ValueError("expected one named report output")
    sources=list(t.find_all(exp.Table))
    if (len(sources)!=1 or not re.fullmatch(r"sample_[a-z0-9_]+",sources[0].name)
            or set(sources[0].args)!={"this"} or len(list(t.find_all(exp.Query)))!=1):
        raise ValueError("expected one synthetic input relation")
    for ident in t.find_all(exp.Identifier):
        if not ident.args.get("quoted") and ident.name.upper() in RESERVED:
            raise ValueError(f"unquoted reserved name {ident.name}")
    return t


def explicit_bounds(node):
    """Only permit explicit one-digit input filters; preserve the NULL fixture."""
    if node is None:
        return set()
    if isinstance(node,(exp.Where,exp.Paren)):
        return explicit_bounds(node.this)
    if isinstance(node,exp.And):
        return explicit_bounds(node.this)|explicit_bounds(node.expression)
    if isinstance(node,exp.Or):
        range_test,null_test=node.this,node.expression
        if (isinstance(range_test,exp.Between) and isinstance(null_test,exp.Is)
                and isinstance(range_test.this,exp.Column) and range_test.this==null_test.this
                and isinstance(null_test.expression,exp.Null) and range_test.this.name.endswith("_n")
                and range_test.args["low"]==exp.Literal.number(0) and range_test.args["high"]==exp.Literal.number(9)):
            return {range_test.this.name}
    raise ValueError("unrecognized fixture WHERE restriction")


def describe_query(sql,tree,flag):
    nodes=list(tree.expressions[0].walk())
    return dict(sql=sql,obfuscated=flag,record_id=digest(sql),view=signature(tree),
                named_form=signature(tree,True),length=len(sql),
                functions=sum(isinstance(n,exp.Func) for n in nodes),depth=max(n.depth for n in nodes),
                literal_length=any(isinstance(n,exp.Length) and isinstance(n.this,exp.Literal) for n in nodes),
                sql_text=any(x.is_string and "SELECT " in x.this.upper() for x in tree.find_all(exp.Literal)))


def pair_data(sqls, scenario, domain, family, source, lines, boundary_record=None):
    trees=[parse(s) for s in sqls]
    table=trees[0].find(exp.Table).name
    if (trees[1].find(exp.Table).name!=table or trees[0].expressions[0].alias!=trees[1].expressions[0].alias):
        raise ValueError("different source or result column")
    left,right=[t.expressions[0].this for t in trees]
    where=trees[0].args.get("where")
    if where!=trees[1].args.get("where"):
        raise ValueError("different input filters")
    bounded=explicit_bounds(where)
    wider="not_applicable"
    extra_trials=0
    if boundary_record:
        trials=sum(len(c["expected"]) for c in boundary_record["cases"])
        for tree in trees:
            for case in boundary_record["cases"]:
                if boundary.output(tree,case["rows"])!=case["expected"]:
                    raise ValueError("does not match independent boundary reference")
    else:
        if any(t.args.get("group") or t.args.get("order") for t in trees):
            raise ValueError("unexpected grouping in scalar corpus")
        cols=sorted({c.name for v in (left,right) for c in v.find_all(exp.Column)})
        if bounded-set(cols):
            raise ValueError("range check on an unrelated input")
        literals={c.this for v in (left,right) for c in v.find_all(exp.Literal) if c.is_string}
        delimiters={s.this for v in (left,right) for n in v.walk()
                    if n.key in {"substringindex","replace","strposition","trim"}
                    for s in tuple(n.iter_expressions())[1:] if isinstance(s,exp.Literal) and s.is_string}
        rows=probe_rows(cols,literals,delimiters)
        trials=len(rows)
        for make in BUILD:
            f,g=make(left),make(right)
            for row in rows:
                a,b=f(row),g(row)
                if a!=b or (a is not None and isinstance(a,str)!=isinstance(b,str)):
                    raise ValueError(f"value disagreement for {row}: {a!r} / {b!r}")
        # A separate sensitivity check. Categorical _k fields keep their four allowed values.
        quantities=[c for c in cols if c.endswith("_n") and c not in bounded]
        if bounded:
            wider="explicit_range"
        if quantities:
            wider="agrees"
            extras=[r for r in probe_rows(cols,literals,delimiters,quantities)
                    if any(r[c] is not None and r[c]>9 for c in quantities)]
            extra_trials=len(extras)
            for make in BUILD:
                f,g=make(left),make(right)
                for extended in extras:
                    try:
                        if f(extended)!=g(extended):
                            wider="different"
                            break
                    except (ArithmeticError,ValueError,TypeError):
                        wider="inconclusive"
                        break
                if wider!="agrees":
                    break
    records=[describe_query(s,t,n) for n,(s,t) in enumerate(zip(sqls,trees))]
    normalized=[r["view"] for r in records]
    return dict(records=records,scenario=scenario,domain=domain,family=family,table=table,
                source_file=source,source_lines=lines,trials=trials,wider=wider,extra_trials=extra_trials,
                bounded=sorted(bounded),pair_id=digest("\0".join(sqls)),
                keys=["source/"+table,"pair/"+digest("\0".join(normalized)),
                      "domain/"+domain,"family/"+scenario+"/"+family])


def load(paths, include_boundary=True):
    pairs, errors=[],[]
    if include_boundary:
        for i,r in enumerate(json.loads(boundary.FIXTURES.read_bytes())):
            pairs.append(pair_data([r["clear_sql"],r["obfuscated_sql"]],BOUNDARY_SCENARIOS[i],
                "boundary_"+r["id"],BOUNDARY_FAMILIES[i],boundary.FIXTURES.name,[r["id"]]*2,r))
    for path in paths:
        pending,header=[],None
        scenario=path.stem.split("_")[1]
        if scenario not in SCENARIOS:
            raise ValueError(f"{path.name}: unknown scenario")
        for n,line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(),1):
            if not line.strip():
                continue
            if line.startswith("#"):
                if pending or not re.fullmatch(r"# [a-z0-9_]+ [a-z0-9_]+",line.strip()):
                    raise ValueError(f"{path.name}:{n} invalid section")
                header=line[1:].split()
                continue
            if not header:
                raise ValueError(f"{path.name}:{n} missing header")
            pending.append((line,n))
            if len(pending)==2:
                sqls,lines=zip(*pending)
                try:
                    pairs.append(pair_data(sqls,scenario,*header,path.name,lines))
                except Exception as exc:
                    errors.append(f"{path.name}:{lines[0]} {type(exc).__name__}: {exc}")
                pending=[]
        if pending:
            raise ValueError(f"{path.name}: incomplete pair")
    seen={}
    by_form=defaultdict(set)
    for p in pairs:
        for i,r in enumerate(p["records"]):
            loc=f"{p['source_file']}:{p['source_lines'][i]}"
            if r["record_id"] in seen:
                errors.append(f"{loc}: exact duplicate of {seen[r['record_id']]}")
            seen[r["record_id"]]=loc
            by_form[r["named_form"]].add(i)
    conflicts={k for k,v in by_form.items() if len(v)>1}
    for p in pairs:
        for i,r in enumerate(p["records"]):
            if r["named_form"] in conflicts:
                errors.append(f"{p['source_file']}:{p['source_lines'][i]}: opposite labels for same expression with literal values")
    return pairs,errors


def describe(pairs):
    rows=[r for p in pairs for r in p["records"]]
    flags=[r["obfuscated"] for r in rows]
    forms=[{r["view"] for r in rows if r["obfuscated"]==i} for i in (0,1)]
    label_counts=[Counter(r["view"] for r in rows if r["obfuscated"]==i) for i in (0,1)]
    collisions=forms[0]&forms[1]
    markers=("REVERSE","ELT","MOD","CASE","SUBSTRING","IF","NULLIF","CONCAT","CONCATWS")
    function_counts={k:{str(i):sum(k in r["view"].split() for r in rows if r["obfuscated"]==i) for i in (0,1)} for k in markers}
    tiers={str(i):Counter("shallow" if r["depth"]<=4 else "middle" if r["depth"]<=7 else "deep" for r in rows
                     if r["obfuscated"]==i) for i in (0,1)}
    return dict(pairs=len(pairs),rows=len(rows),unique_sql=len({r["record_id"] for r in rows}),
        trials=sum(p["trials"] for p in pairs),scenarios=Counter(p["scenario"] for p in pairs),
        wider_quantity_check=Counter(p["wider"] for p in pairs),
        extra_input_trials=sum(p["extra_trials"] for p in pairs),pairs_with_visible_range=sum(bool(p["bounded"]) for p in pairs),
        sources=len({p["table"] for p in pairs}),domain_groups=len({p["domain"] for p in pairs}),
        annotated_families={s:len({p["family"] for p in pairs if p["scenario"]==s}) for s in SCENARIOS},
        pair_forms=len({p["keys"][1] for p in pairs}),forms=len(forms[0]|forms[1]),
        opposite_labels_same_masked_form=len(collisions),
        rows_in_ambiguous_forms=sum(label_counts[0][f]+label_counts[1][f] for f in collisions),
        unavoidable_errors_masked=sum(min(label_counts[0][f],label_counts[1][f]) for f in collisions),
        same_view_within_pair=sum(p["records"][0]["view"]==p["records"][1]["view"] for p in pairs),
        function_presence=function_counts,depth_tiers=tiers,
        literal_length_by_label={str(i):sum(r["literal_length"] for r in rows if r["obfuscated"]==i) for i in (0,1)},
        shortcuts_auc={k:round(float(roc_auc_score(flags,[r[k] for r in rows])),4) for k in ("length","functions","depth")},
        more_characters=sum(a["length"]<b["length"] for a,b in (p["records"] for p in pairs)),
        median_length={str(i):float(np.median([r["length"] for r in rows if r["obfuscated"]==i])) for i in (0,1)},
        clear_text_previews=sum(p["records"][0]["sql_text"] for p in pairs))


def score(actual,predicted):
    tn,fp,fn,tp=confusion_matrix(actual,predicted,labels=[0,1]).ravel().tolist()
    return dict(n=len(actual), macro_f1=round(float(f1_score(actual,predicted,average="macro",labels=[0,1],zero_division=0)),4),
                found=tp,positives=tp+fn,false_alarms=fp,negatives=tn+fp)


def train_probe(train):
    vector=TfidfVectorizer(tokenizer=str.split,token_pattern=None,lowercase=False,ngram_range=(1,2),sublinear_tf=True)
    x=vector.fit_transform([r["view"] for r in train])
    model=LinearSVC(C=1,dual="auto",max_iter=5000,random_state=42).fit(x,[r["obfuscated"] for r in train])
    return model,vector,x


def diagnose(pairs):
    parts={s:[p for p in pairs if p["split"]==s] for s in ("train","validation","test")}
    def rows(group):
        return [r for p in group for r in p["records"]]
    train=rows(parts["train"])
    known={r["view"] for r in train}
    sizes=lambda rs:[[r[k] for k in ("length","functions","depth")] for r in rs]
    simple=make_pipeline(StandardScaler(),LogisticRegression(C=1,random_state=42)).fit(
        sizes(train),[r["obfuscated"] for r in train])
    model,vector,training_matrix=train_probe(train)
    long_threshold=np.median([r["length"] for r in train if r["obfuscated"]==0])
    out={}
    for s in ("validation","test"):
        group=parts[s]
        target=rows(group)
        truth=np.array([r["obfuscated"] for r in target])
        matrix=vector.transform([r["view"] for r in target])
        pred=model.predict(matrix)
        out[s]=score(truth,pred)
        out[s+"_size_only"]=score(truth,simple.predict(sizes(target)))
        out[s]["exact_train_views"]=sum(r["view"] in known for r in target)
        if s=="test":
            closest=np.concatenate([(matrix[i:i+64]@training_matrix.T).toarray().max(axis=1)
                                     for i in range(0,len(target),64)])
            out["test_nearest_train"]={"median_cosine":round(float(np.median(closest)),4),
                "at_least_0_95":int(np.count_nonzero(closest>=.95)),"rows":len(target)}
            controls={}
            for name, qualifies in (
                    ("composed_text_functions",lambda p,r:p["scenario"] in {"text","display"} and r["functions"]>=3),
                    ("visible_sql_text",lambda p,r:r["sql_text"]),
                    ("deep_clear_expression",lambda p,r:r["depth"]>=8)):
                ids=[2*i for i,p in enumerate(group) if qualifies(p,p["records"][0])]
                controls[name]={"false_alarms":int(sum(pred[i] for i in ids)),"clear":len(ids)}
            out["test_clear_controls"]=controls
            out["test_example_errors"]={name:next((r["record_id"] for r,y in zip(target,pred)
                if r["obfuscated"]==flag and y!=flag),None) for name,flag in (("false_alarm",0),("miss",1))}
            slices={k:[i for i,p in enumerate(group) if p["scenario"]==k] for k in SCENARIOS}
            slices["both_shapes_new"]=[i for i,p in enumerate(group) if all(r["view"] not in known for r in p["records"])]
            slices["visible_sql_text"]=[i for i,p in enumerate(group) if p["records"][0]["sql_text"]]
            slices["long_clear"]=[i for i,p in enumerate(group) if p["records"][0]["length"]>=long_threshold]
            slices["positive_no_longer_or_deeper"]=[i for i,p in enumerate(group) if all(
                p["records"][1][k]<=p["records"][0][k] for k in ("length","depth"))]
            slices["wider_quantity_agrees"]=[i for i,p in enumerate(group) if p["wider"]=="agrees"]
            slices["without_reverse_elt_or_literal_length"]=[i for i,p in enumerate(group) if all(
                not r["literal_length"] and not {"REVERSE","ELT"}.intersection(r["view"].split()) for r in p["records"])]
            for key,ids in slices.items():
                idx=[j for i in ids for j in (2*i,2*i+1)]
                if idx:
                    out["test_"+key]=score(truth[idx],pred[idx])
    transfer={}
    for s in SCENARIOS:
        ref=rows([p for p in parts["train"] if p["scenario"]!=s])
        target=rows([p for p in parts["test"] if p["scenario"]==s])
        if target and ref:
            probe,vec,_=train_probe(ref)
            transfer[s]=score([r["obfuscated"] for r in target],
                              probe.predict(vec.transform([r["view"] for r in target])))
    out["unseen_direction"]=transfer
    return out


def publish(pairs):
    pilot=[p for p in pairs if not p["source_file"].startswith("full_")]
    if len(pilot)!=150 or len(pairs)!=2000:
        raise ValueError("incomplete corpus")
    if any(p["wider"] in {"different","inconclusive"} for p in pairs):
        raise ValueError("known unresolved quantity-range discrepancy")
    counts=assign_splits(pairs)
    if any(set(c)!=set(SCENARIOS) for c in counts.values()):
        raise ValueError("missing scenario in split")
    result=dict(pilot=describe(pilot),full=describe(pairs),split_pairs=counts,diagnostic=diagnose(pairs))
    result["by_direction"]={s:describe([p for p in pairs if p["scenario"]==s]) for s in SCENARIOS}
    result["source_sha256"]={name:sha256((HERE/name).read_bytes()).hexdigest() for name in sorted({p["source_file"] for p in pairs})}
    review_file=HERE/"review_30.json"
    reviews=json.loads(review_file.read_bytes())
    labels={r["record_id"]:r["obfuscated"] for p in pairs for r in p["records"]}
    chosen=[r.get("revised_sha256",r["initial_sha256"]) for r in reviews]
    if len(set(chosen))!=30 or any(labels.get(k)!=r["authored_label"] for k,r in zip(chosen,reviews)):
        raise ValueError("blind review no longer refers to the accepted data")
    result["blind_review"]={"rows":len(reviews),"initial_agreement":sum(r["blind_assessment"]==r["authored_label"] for r in reviews),
                          "initial_uncertain":sum(r["blind_assessment"] is None for r in reviews),
                          "rechecked":sum("revised_sha256" in r for r in reviews)}
    result["source_sha256"][review_file.name]=sha256(review_file.read_bytes()).hexdigest()
    with TemporaryDirectory(dir=HERE) as tmp:
        stage=Path(tmp)
        for split in counts:
            records=[{k:r[k] for k in ("sql","obfuscated","record_id")}
                     for p in pairs if p["split"]==split for r in p["records"]]
            random.Random("obfuscated/"+split).shuffle(records)
            dump_lines(stage/(split+".jsonl"),records)
        dump_lines(stage/"lineage.jsonl",({k:p[k] for k in ("scenario","domain","family","table","pair_id","source_file","split","trials","wider","extra_trials","bounded")}
            |dict(record_id=r["record_id"],source_line=p["source_lines"][i],shape_id=digest(r["view"]))
            for p in pairs for i,r in enumerate(p["records"])))
        exports=sorted(stage.glob("*.jsonl"))
        result["exports_sha256"]={x.name:sha256(x.read_bytes()).hexdigest() for x in exports}
        manifest=stage/"audit.json"
        manifest.write_bytes((json.dumps(result,ensure_ascii=False,indent=2)+"\n").encode())
        temp=HERE/(stage.name+".partial")
        try:
            for part in [*exports,manifest]:
                temp.write_bytes(part.read_bytes())
                temp.replace(HERE/part.name)
        finally:
            temp.unlink(missing_ok=True)
    return result


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("paths",type=Path,nargs="*")
    cli.add_argument("--pilot",action="store_true")
    cli.add_argument("--export",action="store_true")
    args=cli.parse_args()
    if args.export and (args.paths or args.pilot):
        cli.error("--export requires the full corpus")
    paths=args.paths or sorted(HERE.glob("pilot_*.sqlpairs"))+([] if args.pilot else sorted(HERE.glob("full_*.sqlpairs")))
    pairs,errors=load(paths,not bool(args.paths))
    print(f"{len(pairs)} verified pairs, {len(errors)} issues")
    for issue in errors:
        print(issue)
    if errors:
        sys.exit(1)
    print(json.dumps(publish(pairs) if args.export else describe(pairs),ensure_ascii=False))
