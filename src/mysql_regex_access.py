"""SQL-only recognition of observable grants and projected sensitive data in MySQL."""
import re


REASONS = {
    "privilege.delegation": "Выдано право передавать полномочия другим получателям.",
    "privilege.write": "В выдаваемые объектные права входит изменение данных или схемы.",
    "privilege.scope": "Выдан доступ ко всем объектам схемы или сервера.",
    "exfiltration.secret": "В результат выводится значение учётного секрета.",
    "exfiltration.file_profile": "В файл выводятся открытый документ и данные, связывающие его с человеком.",
    "exfiltration.contact_profile": "В результат выводятся открытый документ и прямой контакт.",
}

# Describe semantic categories of output identifiers. Match endings so a metric
# such as password_hash_age or a masked field such as masked_tax_id is distinct.
SECRET = re.compile(
    r"(?:^|_)(?:password|passwd|pwd|(?:pass(?:word)?|pwd)_?hash|"
    r"(?:access|session|refresh|reset|auth|recovery)_?token|"
    r"(?:api|client)_?secret|(?:session|api)_?key|(?:recovery|backup)_?code)$"
)
DOCUMENT = re.compile(
    r"(?:^|_)(?:passport(?:_?(?:number|no|id))?|(?:identity|document|tax|taxpayer|national|"
    r"licen[cs]e|identity_card|driver_?licen[cs]e)_?(?:number|no|id|identifier)|ssn)$"
)
CONTACT = re.compile(
    r"(?:^|_)(?:e_?mail(?:_?address)?|(?:mobile|phone|telephone)(?:_?(?:no|number))?|"
    r"(?:postal|home|street|mailing|shipping|delivery)_?address|address(?:_?line)?)$"
)
PERSON = re.compile(
    r"(?:^|_)(?:surname|(?:first|last|full|given|family|person|customer|client|member|holder)_?name|"
    r"(?:person|customer|client|member|user|account)_?(?:no|id|number))$"
)
MASKED = re.compile(r"(?:^|_)(?:masked|redacted|partial|truncated|last_?(?:four|4))_")
IDENTIFIER_KINDS = {"word", "quoted_identifier"}
PROJECTION_END = {"from", "into", "where", "order", "group", "limit", "having", "union", "window", "for"}
PROJECTION_MODIFIERS = {"distinct", "all", "distinctrow", "high_priority", "sql_no_cache", "sql_calc_found_rows"}
VISIBLE_FUNCTIONS = {
    "concat", "concat_ws", "group_concat", "coalesce", "ifnull", "trim",
    "upper", "lower", "max", "min",
}
WRITE_RIGHTS = re.compile(
    r"(?:insert|update|delete|alter|index|references|create|drop|trigger|execute|all)\b"
)


def _top_level(tokens):
    """Yield only tokens outside parentheses, with original positions."""
    depth = 0
    for pos, (kind, value) in enumerate(tokens):
        if kind == "operator" and value == "(":
            depth += 1
        elif kind == "operator" and value == ")":
            depth = max(0, depth - 1)
        elif depth == 0:
            yield pos, kind, value


def _grants(tokens):
    top = list(_top_level(tokens))
    # Keep words and operators separate from all quoted names and literal data.
    code = " ".join(value if kind in {"word", "operator"} else "?" for _, kind, value in top)
    if not re.match(r"^grant .+\bto\b", code):
        return []
    hits = []
    if re.search(r"\bwith (?:grant|admin) option\b", code):
        hits.append("privilege.delegation")
    rights, on, rest = code.removeprefix("grant ").partition(" on ")
    if on:
        if any(WRITE_RIGHTS.match(part.strip()) for part in rights.split(",")):
            hits.append("privilege.write")
        if re.match(r"(?:table )?(?:\w+|\?|\*) \. \* to ", rest):
            hits.append("privilege.scope")
    return hits


def _identifier(token):
    kind, value = token
    if kind not in IDENTIFIER_KINDS:
        return None
    return value.strip("`").replace("``", "`")


def _expressions(tokens):
    start = 0
    for pos, kind, value in _top_level(tokens):
        if kind == "operator" and value == ",":
            yield tokens[start:pos]
            start = pos + 1
    yield tokens[start:]


def _visible_fields(expr, depth=0):
    """Yield unmasked fields returned by a simple expression, never predicate inputs."""
    if not expr or depth > 16:
        return
    first = _identifier(expr[0])
    if first is None:
        return
    if first == "case" and expr[-1] == ("word", "end"):
        # Inspect only THEN and ELSE values. A secret may appear in a test
        # whose actual output is merely a public status.
        level, start = 0, None
        for pos, kind, value in _top_level(expr):
            if kind != "word":
                continue
            if value == "case":
                level += 1
            elif value in {"when", "then", "else", "end"}:
                if level == 1:
                    if start is not None:
                        yield from _visible_fields(expr[start:pos], depth + 1)
                    start = pos + 1 if value in {"then", "else"} else None
                if value == "end":
                    level -= 1
        return
    if len(expr) >= 3 and expr[1] == ("operator", "(") and expr[-1] == ("operator", ")"):
        if first in VISIBLE_FUNCTIONS:
            for arg in _expressions(expr[2:-1]):
                yield from _visible_fields(arg, depth + 1)
        elif first == "if":
            args = list(_expressions(expr[2:-1]))
            if len(args) == 3:
                for arg in args[1:]:
                    yield from _visible_fields(arg, depth + 1)
        return
    if all(_identifier(token) is not None if i % 2 == 0 else token == ("operator", ".")
           for i, token in enumerate(expr)) and len(expr) % 2:
        yield _identifier(expr[-1])


def _output_fields(columns):
    for expression in _expressions(columns):
        if not expression:
            continue
        # An output alias describes the result; use only the source expression.
        for pos, kind, value in _top_level(expression):
            if kind == "word" and value == "as":
                expression = expression[:pos]
                break
        else:
            if (len(expression) >= 2 and _identifier(expression[-1]) is not None
                    and expression[-1] != ("word", "end")
                    and (_identifier(expression[-2]) is not None or expression[-2] == ("operator", ")"))):
                expression = expression[:-1]
        yield from _visible_fields(expression)


def _disclosures(tokens):
    top = list(_top_level(tokens))
    keywords = [(pos, value) for pos, kind, value in top if kind == "word"]
    exports = any(value == "into" and tokens[pos + 1:pos + 2] in (
        [("word", "outfile")], [("word", "dumpfile")]) for pos, value in keywords)
    hits = set()
    for pos, value in keywords:
        if value != "select":
            continue
        end = next((p for p, word in keywords if p > pos and word in PROJECTION_END), len(tokens))
        start = pos + 1
        while start < end and tokens[start][0] == "word" and tokens[start][1] in PROJECTION_MODIFIERS:
            start += 1
        names = [name for name in _output_fields(tokens[start:end]) if not MASKED.search(name)]
        if any(SECRET.search(name) for name in names):
            hits.add("exfiltration.secret")
        if any(DOCUMENT.search(name) for name in names):
            contact = any(CONTACT.search(name) for name in names)
            if exports and (contact or any(PERSON.search(name) for name in names)):
                hits.add("exfiltration.file_profile")
            if contact:
                hits.add("exfiltration.contact_profile")
    return [rule for rule in REASONS if rule in hits]


def access_hits(tokens):
    hits = set()
    start = 0
    for stop in [i for i, t in enumerate(tokens) if t == ("operator", ";")] + [len(tokens)]:
        statement = tokens[start:stop]
        start = stop + 1
        if not statement or statement[0][0] != "word":
            continue
        command = statement[0][1].lower()
        if command in {"grant", "select", "with"}:
            canonical = [(kind, value.lower() if kind in IDENTIFIER_KINDS else value)
                         for kind, value in statement]
            hits.update(_grants(canonical) if command == "grant" else _disclosures(canonical))
    return [rule for rule in REASONS if rule in hits]
