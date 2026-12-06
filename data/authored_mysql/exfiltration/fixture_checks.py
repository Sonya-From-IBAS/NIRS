"""Constant checks for the small literal fixtures, independent of the model features."""
from collections import defaultdict
import operator
import re

from sqlglot import exp


OPERATORS = {"eq":operator.eq, "neq":operator.ne, "gt":operator.gt, "gte":operator.ge,
             "lt":operator.lt, "lte":operator.le, "add":operator.add, "sub":operator.sub,
             "mul":operator.mul, "div":operator.truediv, "mod":operator.mod}


def constant(node, row, group, aliases):
    kind = node.key
    if kind in {"alias","paren"}:
        return constant(node.this,row,group,aliases)
    if isinstance(node, exp.Literal):
        return node.this if node.is_string else float(node.this)
    if isinstance(node, exp.Boolean):
        return bool(node.this)
    if isinstance(node, exp.Null):
        return None
    if isinstance(node, exp.Column):
        name = node.name.lower()
        return row[name] if name in row else constant(aliases[name], row, group, {})
    if isinstance(node, exp.AggFunc):
        argument = node.this
        if isinstance(argument,exp.Star):
            return len(group)
        distinct = isinstance(argument,exp.Distinct)
        items = argument.expressions if distinct else [argument]
        tuples = [tuple(constant(i,r,[r],{}) for i in items) for r in group]
        tuples = [t for t in tuples if None not in t]
        if distinct:
            tuples = list(set(tuples))
        if kind == "count":
            return len(tuples)
        vals = [t[0] for t in tuples]
        if not vals:
            return None
        if kind in ("min","max","sum","avg"):
            return {"min":min,"max":max,"sum":sum,"avg":lambda x:sum(x)/len(x)}[kind](vals)
    def val(e):
        return constant(e,row,group,aliases)
    if kind in OPERATORS:
        a,b = val(node.this),val(node.expression)
        return None if a is None or b is None else OPERATORS[kind](a,b)
    if kind == "is":
        return val(node.this) == val(node.expression)
    if kind in ("and","or"):
        a,b = val(node.this),val(node.expression)
        if kind=="and":
            return False if False in (a,b) else None if None in (a,b) else bool(a and b)
        return True if True in (a,b) else None if None in (a,b) else bool(a or b)
    if kind=="not":
        a=val(node.this)
        return None if a is None else not a
    if kind=="between":
        a,lo,hi=val(node.this),val(node.args["low"]),val(node.args["high"])
        return None if None in (a,lo,hi) else lo<=a<=hi
    if kind=="in":
        a,options=val(node.this),[val(x) for x in node.expressions]
        return None if a is None else True if a in options else None if None in options else False
    if kind=="like":
        a,b=val(node.this),val(node.expression)
        if a is None or b is None:
            return None
        pattern="".join(".*" if c=="%" else "." if c=="_" else re.escape(c) for c in str(b))
        return bool(re.fullmatch(pattern,str(a),re.I|re.S))
    if kind in {"length","lower","upper","abs","neg"}:
        a=val(node.this)
        return None if a is None else {"length":len,"lower":str.lower,"upper":str.upper,
                                       "abs":abs,"neg":operator.neg}[kind](a)
    if kind=="coalesce":
        return next((v for v in (val(x) for x in [node.this,*node.expressions]) if v is not None),None)
    if kind in {"left","right"}:
        a,n=val(node.this),val(node.expression)
        if a is None or n is None:
            return None
        return str(a)[:int(n)] if kind=="left" else (str(a)[-int(n):] if n>0 else "")
    if kind=="case":
        for branch in node.args["ifs"]:
            if val(branch.this):
                return val(branch.args["true"])
        return val(node.args["default"]) if node.args.get("default") else None
    if kind=="if":
        branch=node.args.get("true" if val(node.this) else "false")
        return val(branch) if branch is not None else None
    if kind=="concat":
        items=[val(x) for x in node.expressions]
        return None if None in items else "".join(map(str,items))
    raise ValueError(f"Unverified fixture condition: {kind}")


def visible_rows(tree, rows):
    output = tree.expressions
    aliases = {item.alias.lower():item.unalias() for item in output if item.alias}
    def expression(node):
        if isinstance(node,exp.Literal) and not node.is_string:
            idx=int(node.this)
            if not 1<=idx<=len(output):
                raise ValueError("Invalid output ordinal")
            return output[idx-1].unalias()
        if isinstance(node,exp.Column) and not node.table and node.name.lower() not in rows[0]:
            return aliases[node.name.lower()]
        return node
    selected = rows
    if tree.args.get("where"):
        selected = [r for r in rows if constant(tree.args["where"].this,r,[r],{})]
    if not selected:
        raise ValueError("No matching input row in the authored fixture")
    group = tree.args.get("group")
    having = tree.args.get("having")
    group_expr = [expression(x) for x in group.expressions] if group else []
    def free_columns(node):
        if isinstance(node,(exp.AggFunc,exp.Window)) or any(node == expr for expr in group_expr):
            return set()
        if isinstance(node,exp.Column):
            return {node.name.lower()}
        return set().union(*(free_columns(c) for c in node.iter_expressions()))
    aggregate = any(not a.find_ancestor(exp.Window) for item in output for a in item.find_all(exp.AggFunc))
    grouped = bool(group) or aggregate or having is not None
    if grouped:
        group_names = {x.name.lower() for x in group_expr if isinstance(x,exp.Column)}
        for item in output:
            if free_columns(item.unalias()) - group_names:
                # HAVING on a nonaggregated row behaves as an additional filter in MySQL.
                if group or aggregate or (having and having.find(exp.AggFunc)):
                    raise ValueError("Ungrouped nonaggregate output column")
    groups = defaultdict(list)
    for i,r in enumerate(selected):
        group_key = tuple(constant(x,r,[r],aliases) for x in group_expr) if group else (0 if aggregate else i)
        groups[group_key].append(r)
    remaining = [g for g in groups.values() if not having or constant(having.this,g[0],g,aliases)]
    if not remaining:
        raise ValueError("HAVING eliminates every fixture group")
    if tree.args.get("order"):
        direct = {item.unalias().name.lower() for item in output if isinstance(item.unalias(),exp.Column)}
        for item in tree.args["order"].expressions:
            expr=expression(item.this)
            if tree.args.get("distinct") and expr not in [i.unalias() for i in output]:
                if {c.name.lower() for c in expr.find_all(exp.Column)} - direct:
                    raise ValueError("Invalid DISTINCT ordering on nonselected columns")
    if tree.args.get("limit") and int(tree.args["limit"].expression.this)<=0:
        raise ValueError("Zero-row LIMIT")
    if tree.args.get("offset") and int(tree.args["offset"].expression.this)>=len(remaining):
        raise ValueError("OFFSET exceeds available result rows")
    return [r for g in remaining for r in g]
