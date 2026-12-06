"""Fold the restricted scalar expressions over synthetic input values. No SQL connection."""
from decimal import Decimal, ROUND_HALF_UP
from itertools import product
import math
import operator
import random

from sqlglot import exp

from data.authored_mysql.obfuscated.check_boundary import lpad, quotient, require


def substring(text, start, size=None):
    offset = start-1 if start > 0 else len(text)+start
    if start == 0 or offset < 0:
        return ""
    return text[offset:] if size is None else text[offset:offset+max(size, 0)]


def substring_index(text, delimiter, count):
    if not delimiter or count == 0:
        return ""
    parts = text.split(delimiter)
    return delimiter.join(parts[:count] if count > 0 else parts[count:])


def insert_text(text, start, count, new):
    if start<1 or start>len(text):
        return text
    end = len(text) if count<0 else start-1+count
    return text[:start-1]+new+text[end:]


def trim(text, fragment, side):
    if not fragment:
        return text
    if side != "TRAILING":
        while text.startswith(fragment):
            text = text[len(fragment):]
    if side != "LEADING":
        while text.endswith(fragment):
            text = text[:-len(fragment)]
    return text


def decimal_round(n, places=0):
    return Decimal(n).quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_UP)


def as_text(value):
    if isinstance(value, bool):
        return str(int(value))
    return str(value)


def compiler(fold_case=False):
    def key(value):
        return value.casefold() if fold_case and isinstance(value, str) else value

    def comparison(fn):
        return lambda a,b: fn(key(a),key(b))

    strict = {
        "add":operator.add, "sub":operator.sub, "mul":operator.mul, "neg":operator.neg,
        "intdiv":quotient, "div":lambda a,b:Decimal(a)/Decimal(b) if b else None,
        "mod":lambda a,b:a-b*quotient(a,b) if b else None, "abs":abs,
        "gt":comparison(operator.gt), "gte":comparison(operator.ge),
        "lt":comparison(operator.lt), "lte":comparison(operator.le),
        "eq":comparison(operator.eq), "neq":comparison(operator.ne),
        "least":lambda *x:min(x,key=key), "greatest":lambda *x:max(x,key=key),
        "lower":str.lower, "upper":str.upper, "length":len, "reverse":lambda x:x[::-1],
        "substring":substring, "substringindex":substring_index, "stuff":insert_text,
        "replace":lambda x,a,b:x.replace(a,b) if a else x,
        "left":lambda x,n:x[:max(n,0)], "right":lambda x,n:x[-n:] if n>0 else "",
        "concat":lambda *x:"".join(map(as_text,x)), "repeat":lambda x,n:x*max(n,0),
        "strposition":lambda text,part,pos=1: key(text).find(key(part),pos-1)+1 if pos>=1 else 0,
        "round":decimal_round, "ceil":math.ceil, "floor":math.floor,
        "sign":lambda n:(n>0)-(n<0), "xor":lambda a,b:bool(a)^bool(b),
        "not":operator.not_, "bitwiseand":operator.and_, "bitwiseor":operator.or_, "bitwisexor":operator.xor,
        "bitwiseleftshift":operator.lshift, "bitwiserightshift":operator.rshift,
    }

    def build(node):
        kind = node.key
        if kind == "literal":
            literal = node.this if node.is_string else (Decimal(node.this) if "." in node.this else int(node.this))
            return lambda row:literal
        if kind in {"null","boolean"}:
            literal = None if kind=="null" else node.this
            return lambda row:literal
        if kind == "column":
            return operator.itemgetter(node.name)
        if kind in {"paren","alias"}:
            return build(node.this)
        if kind == "cast":
            target = node.args["to"].this
            convert = {exp.DataType.Type.CHAR:as_text, exp.DataType.Type.TEXT:as_text,
                       exp.DataType.Type.BIGINT:int, exp.DataType.Type.UBIGINT:int}.get(target)
            require(convert, f"Unsupported fixture CAST {target}")
            child = build(node.this)
            return lambda row:None if (v:=child(row)) is None else convert(v)
        if kind == "case":
            selector = build(node.this) if node.this is not None else None
            branches = [(build(b.this),build(b.args["true"])) for b in node.args["ifs"]]
            fallback = build(node.args["default"]) if node.args.get("default") is not None else lambda r:None
            def choose(row):
                source = selector(row) if selector else None
                for condition, out in branches:
                    v = condition(row)
                    if (source is not None and key(v)==key(source)) if selector else v:
                        return out(row)
                return fallback(row)
            return choose
        if kind == "if":
            predicate, yes, no = (build(node.args[k]) for k in ("this","true","false"))
            return lambda row:yes(row) if predicate(row) else no(row)
        if kind == "is":
            child = build(node.this)
            require(isinstance(node.expression,exp.Null), "Only IS NULL is supported")
            return lambda row:child(row) is None
        args = [build(v) for v in node.iter_expressions()]
        if kind == "coalesce":
            return lambda row:next((v for a in args if (v:=a(row)) is not None), None)
        if kind == "elt":
            def at_index(row):
                i=args[0](row)
                if i is None or not 1<=i<len(args):
                    return None
                v=args[i](row)
                return as_text(v) if v is not None else None
            return at_index
        def all_args(row):
            return [a(row) for a in args]
        if kind == "nullif":
            return lambda row:None if key(a:=args[0](row))==key(args[1](row)) else a
        if kind == "nullsafeeq":
            return lambda row:key(args[0](row))==key(args[1](row))
        if kind == "concatws":
            def join(row):
                sep,*items = all_args(row)
                return None if sep is None else as_text(sep).join(as_text(v) for v in items if v is not None)
            return join
        if kind in {"and","or"}:
            def conjunction(row):
                a,b=all_args(row)
                if kind=="and":
                    return False if False in (a,b) else None if None in (a,b) else bool(a and b)
                return True if any(v for v in (a,b) if v is not None) else None if None in (a,b) else False
            return conjunction
        if kind=="anonymous" and node.name.upper()=="FIELD":
            def field(row):
                item,*choices=map(key,all_args(row))
                return choices.index(item)+1 if item is not None and item in choices else 0
            return field
        if kind=="in":
            def inside(row):
                item,*choices=map(key,all_args(row))
                return None if item is None else True if item in choices else None if None in choices else False
            return inside
        if kind=="between":
            op=lambda x,lo,hi:key(lo)<=key(x)<=key(hi)
        elif kind=="pad":
            left = node.args["is_left"]
            op=lpad if left else lambda x,n,fill: None if n<0 or (n>len(x) and not fill) else (x+fill*max(n-len(x),0))[:n]
        elif kind=="trim":
            side = node.args.get("position") or "BOTH"
            op=lambda text,fragment=" ":trim(text,fragment,side)
        elif kind=="length" and node.args.get("binary"):
            op=lambda x:len(x.encode("utf-8"))
        else:
            op=strict.get(kind)
        require(op, f"Unverified scalar operation: {kind} {node.name if kind=='anonymous' else ''}")
        def apply(row):
            items=all_args(row)
            return None if None in items else op(*items)
        return apply
    return build


def probe_rows(columns, string_literals, delimiters=(), wider_columns=()):
    samples = [None, "", " ", " x ", "aB", "abc", "0123", "a-b-c", "xx.yy", "a/b/c",
               "Ab_cd:0", "0", "x"*17, "  Ab  C-d  "]
    samples += [s for s in sorted(string_literals) if len(s)<=40]
    for token in sorted(delimiters):
        if token and len(token)<=12:
            samples.extend([token+"a"+token, "a"+token+token+"b", token*3])
    text = list(dict.fromkeys(samples))
    sets = []
    for column in columns:
        if column.endswith("_txt"):
            sets.append(text)
        elif column.endswith("_n") or column.endswith("_k"):
            choices=[None,*range(10 if column.endswith("_n") else 4)]
            if column in wider_columns:
                choices.extend((10,11,17,23,99))
            sets.append(choices)
        else:
            raise ValueError(f"Unknown fixture domain for {column}")
    if math.prod(map(len,sets))<=320:
        return [dict(zip(columns,vals)) for vals in product(*sets)]
    values=set()
    for i, choices in enumerate(sets):
        for choice in choices:
            for default in (0,-1):
                row=[v[default] for v in sets]
                row[i]=choice
                values.add(tuple(row))
    for j in range(max(map(len,sets))):
        values.add(tuple(v[j%len(v)] for v in sets))
    rng=random.Random(8261)
    values.update(tuple(rng.choice(v) for v in sets) for _ in range(96))
    return [dict(zip(columns,vals)) for vals in sorted(values,key=repr)]
