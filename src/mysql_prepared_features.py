"""Fit-free observed features shared by the contextual corpus and SQLi sources."""
import re
from functools import lru_cache

from mysql_corpus_features import relationships
from sql_views import KEYWORDS, Token, structural_signals
from superviz_observed_parameters import KNOWN, PLACEHOLDER, SQL_TOKENS, TEMPLATE_TOKENS, recover_parameters


def _structure(text):
    tokens = [Token("string" if m.lastgroup=="double_string" else m.lastgroup,
                    m.group(),m.start(),m.end()) for m in SQL_TOKENS.finditer(text)]
    return structural_signals(text,tokens)


@lru_cache(maxsize=2048)
def _template_structure(template):
    # Named and positional placeholders denote a binding in the trusted
    # template regardless of the storage convention used by the source.
    parts=[]
    for m in TEMPLATE_TOKENS.finditer(template):
        if m.lastgroup=="slot":
            parts.append("?")
        elif m.lastgroup in ("string","double_string"):
            parts.append(PLACEHOLDER.sub("?",m.group()))
        else:
            parts.append(m.group())
    return _structure("".join(parts))


def _provided(template, params, types, origin):
    if isinstance(params,dict):
        # Determine order from the trusted template, not PostgreSQL's jsonb
        # object key order. Preserve repeated occurrences of a named binding.
        names=[name for m in TEMPLATE_TOKENS.finditer(template)
               if m.lastgroup in ("slot","string","double_string") for name in PLACEHOLDER.findall(m.group())]
        if set(names)!=set(params):
            raise ValueError("Provided parameter names do not match the SQL template")
        hints=types or {}
        contract=[dict(name=k,type=hints.get(k)) for k in names]
        values=[params[k] for k in names]
    elif isinstance(params,list):
        if not isinstance(types,list) or len(params)!=len(types):
            raise ValueError("Provided positional bindings do not match their parameter contract")
        contract=[dict(name=t["name"],type=t.get("type")) for t in types]
        values=list(params)
    else:
        raise ValueError("Unexpected provided parameter representation")
    return dict(status="complete" if values else "no_parameters", origin=origin or "provided",
                supplied=True, shape_matches=None, values=values, parameter_contract=contract,
                slot_status=["provided_null" if v is None else "provided" for v in values])


def _parameter_features(bindings):
    values = [value for value,status in zip(bindings["values"],bindings["slot_status"],strict=True)
              if status in KNOWN or status in ("provided","provided_null")]
    texts = [str(v) for v in values if v is not None]
    return dict(slots=len(bindings["values"]), observed=len(values), nulls=len(values)-len(texts),
                total_characters=sum(map(len,texts)), longest=max(map(len,texts),default=0),
                numeric_texts=sum(bool(re.fullmatch(r"[+-]?[0-9]+(?:\.[0-9]*)?(?:[eE][+-]?[0-9]+)?",s)) for s in texts),
                quote_characters=sum(s.count("'")+s.count('"') for s in texts),
                whitespace_characters=sum(ch.isspace() for s in texts for ch in s),
                keyword_tokens=sum(m.group().upper() in KEYWORDS for s in texts
                                   for m in SQL_TOKENS.finditer(s) if m.lastgroup=="word"))


def prepare_observation(row):
    """Derive features solely from the observed text, operation contract and context.

    The difference vector subtracts logged structural measurements for the
    template from those for the SQL. It is not a predicate asserting an attack.
    Binding provenance remains available for audit independently of the features.
    """
    sql,template = row["sql_text"],row["template_sql"]
    params,types = row.get("parameters"),row.get("parameter_types")
    if params is None:
        bindings = recover_parameters(sql,template,types)
    else:
        bindings = _provided(template,params,types,row.get("parameter_origin"))
    sql_features = _structure(sql)
    tmpl_features = dict(_template_structure(template)) if template else {}
    delta = {k:diff for k in sql_features.keys() | tmpl_features.keys()
             if (diff:=sql_features.get(k,0)-tmpl_features.get(k,0)) != 0} if template else {}
    context = row.get("context") or {}
    features = dict(sql_structure=sql_features, template_structure=tmpl_features,structure_delta=delta,
                    parameters=_parameter_features(bindings),
                    context=relationships(context) if context.get("policy") is not None else {})
    return dict(bindings=bindings,features=features)


def model_features(record, view="sql_template"):
    """Choose comparable feature blocks without forwarding audit metadata or labels."""
    blocks = {
        "sql_template": ("sql_structure", "template_structure", "structure_delta"),
        "sql_template_parameters": ("sql_structure", "template_structure", "structure_delta", "parameters"),
        "full_context": ("sql_structure", "template_structure", "structure_delta", "parameters", "context"),
    }
    if view not in blocks:
        raise ValueError(f"Unknown feature view: {view}")
    return {f"{block}.{key}": value for block in blocks[view] for key, value in record["features"][block].items()}
