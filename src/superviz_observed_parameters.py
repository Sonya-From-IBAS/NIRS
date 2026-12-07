"""Read positional literal evidence from a rendered MySQL query and a trusted template.

The outputs describe the SQL text under the corpus's default MySQL quoting mode.
They do not reconstruct an HTTP request or an independent driver bind.
"""
import re
from functools import lru_cache

from sql_views import KEYWORDS, TOKEN, Symbols, Token, masked_tokens


PLACEHOLDER = re.compile(r"\{([-A-Za-z_0-9]+)\}")
_lexer = TOKEN.pattern.replace(r"--[^\r\n]*", r"--(?=[\x00-\x20]|$)[^\r\n]*")
# MySQL's default mode permits double-quoted strings. Match escaped double
# quotes with the same rules as escaped single quotes in the common lexer.
_lexer = r'(?P<double_string>"(?:""|\\.|[^"\\])*")|' + _lexer
SQL_TOKENS = re.compile(_lexer, re.DOTALL)
TEMPLATE_TOKENS = re.compile(r"(?P<slot>\{[-A-Za-z_0-9]+\})|" + _lexer, re.DOTALL)
KNOWN = frozenset(("observed_literal", "observed_null", "observed_geometry_expression"))


@lru_cache(maxsize=16384)
def masked_text(sql, template=False):
    """Mask identifiers and literals using the same MySQL lexer as the source audit."""
    if template:
        parts = []
        for token in TEMPLATE_TOKENS.finditer(sql):
            part = token.group()
            if token.lastgroup == "slot":
                part = "?"
            elif token.lastgroup in ("string", "double_string"):
                part = PLACEHOLDER.sub("?", part)
            parts.append(part)
        sql = "".join(parts)
    tokens = [
        Token("string" if t.lastgroup == "double_string" else t.lastgroup, t.group(), t.start(), t.end())
        for t in SQL_TOKENS.finditer(sql)
    ]
    return " ".join(masked_tokens(tokens, Symbols()))


def _tokens(text, lexer):
    tokens = [(m.lastgroup, m.group()) for m in lexer.finditer(text)
              if m.lastgroup not in ("space", "line_comment", "block_comment")]
    if tokens and tokens[-1] == ("operator", ";"):
        tokens.pop()
    return tokens


def _string_content(token):
    # Keep unsupported or mode-dependent escapes unknown. In particular,
    # decoding MySQL's zero-byte escape would not fit a PostgreSQL JSON string.
    if not token or token[0] not in ("'", '"'):
        return None
    quote, inside = token[0], token[1:-1]
    escapes = {"'":"'", '"':'"', "\\":"\\", "n":"\n", "r":"\r", "t":"\t", "b":"\b", "Z":"\x1a"}
    result = []
    i = 0
    while i < len(inside):
        ch = inside[i]
        if ch == "\\":
            i += 1
            if i == len(inside) or inside[i] not in escapes:
                return None
            ch = escapes[inside[i]]
        elif ch == quote and i+1 < len(inside) and inside[i+1] == quote:
            i += 1
        result.append(ch)
        i += 1
    value = "".join(result)
    return None if "\x00" in value else value


@lru_cache(maxsize=1024)
def _plan(template):
    tokens, names = [], []
    for kind, token in _tokens(template, TEMPLATE_TOKENS):
        slots = []
        if kind in ("slot", "string", "double_string"):
            for name in PLACEHOLDER.findall(token):
                slots.append(len(names))
                names.append(name)
        tokens.append((kind, token, slots))
    return tokens, names


def _fixed_equal(expected, actual):
    kind, text = expected
    other, observed = actual
    if (kind in ("string","double_string") and other in ("string","double_string")):
        if text == observed:
            return True
        content = _string_content(text)
        return content is not None and content == _string_content(observed)
    if kind != other:
        return False
    if kind == "word" and text.upper() in KEYWORDS:
        return text.upper() == observed.upper()
    return text == observed


def _scalar(actual, at, declared):
    kind, text = actual[at]
    if declared == "geometry_constructor":
        segment = actual[at:at+6]
        if (len(segment) == 6 and text.upper() == "ST_GEOMFROMTEXT" and
                segment[1] == ("operator","(") and segment[2][0] in ("string","double_string") and
                segment[3] == ("operator",",") and segment[4][0] == "number" and segment[5] == ("operator",")")):
            return at+6, "observed_geometry_expression", "".join(t for _,t in segment)
    if kind == "word" and text.upper() == "NULL":
        return at+1, "observed_null", None
    if kind in ("number","hex"):
        return at+1, "observed_literal", text
    if text in ("+","-") and at+1 < len(actual) and actual[at+1][0] == "number":
        return at+2, "observed_literal", text + actual[at+1][1]
    return at, "unresolved", None


def _literal(expected, actual, how_many):
    if actual[0] not in ("string","double_string"):
        return False, "unresolved", None
    pattern, value = _string_content(expected), _string_content(actual[1])
    if pattern is None or value is None:
        return None, "unsupported_literal", None
    fixed = [piece for idx,piece in enumerate(PLACEHOLDER.split(pattern)) if idx % 2 == 0]
    if len(fixed) != how_many+1:
        return None, "unsupported_literal", None
    left, right = fixed[0], fixed[-1]
    if len(value)<len(left)+len(right) or not value.startswith(left) or not value.endswith(right):
        return False, "unresolved", None
    inner = value[len(left):len(value)-len(right)]
    if how_many == 1:
        return True, "observed_literal", inner
    for piece in fixed[1:-1]:
        at = inner.find(piece)
        if at == -1:
            return False, "unresolved", None
        inner = inner[at+len(piece):]
    return True, "ambiguous_literal", None


def recover_parameters(sql, template, types=None):
    """Return one value/status/contract entry per configured placeholder occurrence.

    SQL NULL has value None with status observed_null. Unknown entries also use
    None, with their own statuses. Numeric and hex lexemes are strings to retain
    precision and spelling. Partial evidence includes only prefix slots whose
    following fixed token matched. No binding values originate from the driver.
    """
    expected, names = _plan(template or "")
    types = types or {}
    contract = [{"name":name, "type":types.get(name)} for name in names]
    states, values = ["unresolved"] * len(names), [None] * len(names)
    shape = None
    if template and "conditions" not in names:
        actual = _tokens(sql, SQL_TOKENS)
        at, pending, shape = 0, [], True
        for kind, token, slots in expected:
            if at >= len(actual):
                shape = False
                break
            if not slots:
                if not _fixed_equal((kind,token), actual[at]):
                    shape = False
                    break
                pending = []
                at += 1
                continue
            if kind == "slot":
                end, state, value = _scalar(actual,at,types.get(names[slots[0]]))
                ok = end != at
            else:
                ok, state, value = _literal(token,actual[at],len(slots))
                end = at+1
            if ok is not True:
                shape = ok
                if state == "unsupported_literal":
                    for i in slots:
                        states[i] = state
                break
            at = end
            pending.extend(slots)
            for i in slots:
                states[i],values[i] = state,value
        if shape is True and at != len(actual):
            shape = False
        if shape is not True:
            for i in pending:
                states[i], values[i] = "unresolved_boundary", None
    elif "conditions" in names:
        states = ["dynamic_template"] * len(names)

    by_name = {}
    for i,name in enumerate(names):
        if states[i] in KNOWN:
            by_name.setdefault(name,[]).append(i)
    for indexes in by_name.values():
        if len({(states[i],values[i]) for i in indexes}) > 1:
            for i in indexes:
                states[i],values[i] = "conflicting_repeated_slot",None

    known = sum(state in KNOWN for state in states)
    if shape is True and known == len(names):
        status = "complete" if names else "no_parameters"
    else:
        status = "partial" if known else "unresolved"
    origin = "recovered_from_sql" if known else "not_applicable" if status=="no_parameters" else "unavailable"
    return dict(status=status, origin=origin, supplied=False, shape_matches=shape,
                values=values, slot_status=states, parameter_contract=contract)
