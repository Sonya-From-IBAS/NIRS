"""Conservative MySQL text rules for deliberately obscured expressions."""

import re


REASONS = {
    "obfuscated.reverse_roundtrip": "Вложенные развороты скрывают порядок частей одного выражения.",
    "obfuscated.measured_padding": "Число вычисляется через длину искусственно построенной строки.",
    "obfuscated.arithmetic_cancellation": "В одном выражении прибавляют и вычитают одну и ту же константу.",
    "obfuscated.coded_choice": "Вариант результата выбирает индекс, построенный из условий и арифметики.",
    "obfuscated.transformed_branch": "Ветвь CASE выбирается по битовой или составной арифметической замене исходного значения.",
    "obfuscated.literal_fragment": "Часть составного результата восстанавливается из преобразованного литерала.",
    "obfuscated.literal_length": "В арифметическое выражение подставлена длина фиксированного литерала.",
}

_FUNCTIONS = set("""
    CONCAT CONCAT_WS REVERSE LEFT RIGHT INSERT SUBSTRING SUBSTR MID ELT
    CHAR_LENGTH CHARACTER_LENGTH LENGTH OCTET_LENGTH REPEAT COALESCE IFNULL IF
    SIGN MOD ABS NULLIF GREATEST LEAST
""".split())
_WORDS = _FUNCTIONS | {"DIV", "IS", "NULL", "CASE", "WHEN", "THEN", "ELSE", "END",
                       "TRIM", "LTRIM", "RTRIM", "REPLACE"}
_LENGTH = {"LENGTH", "CHAR_LENGTH", "OCTET_LENGTH", "CHARACTER_LENGTH"}
_SLICES = {"LEFT", "RIGHT", "SUBSTRING", "SUBSTR", "MID"}
_ASSEMBLY = {"CONCAT", "CONCAT_WS", "ELT", "IF", "COALESCE", "IFNULL"}
_ARITHMETIC = {"+", "-", "*", "/", "%", "DIV", "MOD"}
_INTEGER = re.compile(r"[0-9]+\Z")
_CANCEL = re.compile(
    r"(?:^| )(?P<base>NAME|\)) (?P<op>[+-]) (?P<n>[1-9][0-9]*) "
    r"(?P<undo>[+-]) (?P=n)(?![\w.]| (?:[*/%]|DIV|MOD|<<|>>)(?: |$))(?= |$)"
)
_COMPARISON = re.compile(r"(?:^| )(?:IS|<=>|>=|<=|<>|!=|=|<|>)(?= |$)")
_INDEX_TRANSFORM = re.compile(r"(?:^| )(?:[-*%/]|DIV|MOD|SIGN|ABS|CHAR_LENGTH|LENGTH)(?= |$)")
_REVERSAL = re.compile(r"^(?:CONCAT|CONCAT_WS|INSERT|TRIM|LTRIM|RTRIM|REPLACE|SUBSTRING) \(.*\bREVERSE \(|^REVERSE \(")
_PADDING = re.compile(r"^(?:LEFT|RIGHT|SUBSTRING|SUBSTR|MID|REPEAT) \( LIT , .*\bNAME\b")
_CLIPPED_FILL = re.compile(r"^(?:LEFT|RIGHT|SUBSTRING|SUBSTR|MID) \( (?:SUBSTRING \( )?REPEAT \( LIT , .*\bNAME\b")
_PREFIXED_LENGTH = re.compile(r"^CONCAT \( (?:LIT , .*\bNAME\b|.*\bNAME\b .*?, LIT \)$)")
_LOOKUP = re.compile(r"\b(?:MOD|SIGN|ABS) \(")
_CASE_KEY = re.compile(r"\bCASE ((?:(?!\b(?:CASE|WHEN|SELECT|END)\b)[A-Z0-9_+*/%^&|()=<>!., -]){1,160}) WHEN -? ?[0-9]")


def _pieces(tokens):
    for kind, value in tokens:
        if kind == "word":
            word = value.upper()
            yield word if word in _WORDS else "NAME"
        elif kind in {"string", "double_string", "hex"}:
            yield "LIT"
        elif kind == "number":
            yield value if _INTEGER.fullmatch(value) else "NUM"
        elif kind == "operator":
            yield value
        else:
            yield "NAME" if kind == "quoted_identifier" else "OTHER"


def obfuscation_hits(tokens):
    """Return all matched rule IDs in their declared order, without decoding SQL."""
    pieces = list(_pieces(tokens))
    hits = set()
    view = " ".join(pieces)
    if any(m["op"] != m["undo"] for m in _CANCEL.finditer(view)):
        hits.add("obfuscated.arithmetic_cancellation")
    for key in _CASE_KEY.finditer(view):
        formula = key[1].split()
        if ("NAME" in formula and ("^" in formula or "&" in formula or
                ("*" in formula and sum(token in _ARITHMETIC for token in formula) >= 2))):
            hits.add("obfuscated.transformed_branch")

    # Keep argument and call boundaries. Two similar calls in neighbouring
    # SELECT columns must not be interpreted as a nested transformation.
    frames = []
    for pos, part in enumerate(pieces):
        if part == "(":
            frames.append((pos, None))
        elif part == "," and frames and frames[-1][1] is None:
            frames[-1] = (frames[-1][0], pos)
        elif part == ")" and frames:
            opening, comma = frames.pop()
            name = pieces[opening - 1] if opening else ""
            if name not in _FUNCTIONS or pos - opening > 256:
                continue
            args = pieces[opening + 1:pos]
            first = pieces[opening + 1:comma] if comma is not None else args
            parent_open = frames[-1][0] if frames else 0
            parent = pieces[parent_open - 1] if parent_open else ""
            if name == "REVERSE" and _REVERSAL.search(" ".join(first)):
                hits.add("obfuscated.reverse_roundtrip")
            if name in _LENGTH:
                body = " ".join(first)
                scaled_comparison = (pos + 2 < len(pieces)
                                     and pieces[pos + 1] in {">", "<", "=", ">=", "<="}
                                     and _INTEGER.fullmatch(pieces[pos + 2]))
                if (_PADDING.search(body) or _CLIPPED_FILL.search(body)
                        or (scaled_comparison and _PREFIXED_LENGTH.search(body))):
                    hits.add("obfuscated.measured_padding")
                if first == ["LIT"] and (
                    (opening >= 2 and pieces[opening - 2] in _ARITHMETIC)
                    or (pos + 1 < len(pieces) and pieces[pos + 1] in _ARITHMETIC)
                ):
                    hits.add("obfuscated.literal_length")
            if name == "ELT" and comma is not None and pieces[comma + 1:pos].count("LIT") >= 2:
                index = " ".join(first)
                comparisons = _COMPARISON.findall(index)
                transforms_choice = _LOOKUP.search(index) and any(t in _ARITHMETIC for t in first)
                if transforms_choice or (comparisons and (len(comparisons) >= 2 or _INDEX_TRANSFORM.search(index))):
                    hits.add("obfuscated.coded_choice")
            if name in {"SUBSTRING", "SUBSTR", "MID"} and first == ["LIT"] and comma is not None:
                offsets = pieces[comma + 1:pos]
                if _LOOKUP.search(" ".join(offsets)) and any(t in _ARITHMETIC for t in offsets):
                    hits.add("obfuscated.coded_choice")
            if parent in _ASSEMBLY and first == ["LIT"]:
                if name == "REVERSE" or (name in _SLICES and comma is not None
                                         and all(t == "," or _INTEGER.fullmatch(t)
                                                 for t in pieces[comma + 1:pos])):
                    hits.add("obfuscated.literal_fragment")
    return [rule_id for rule_id in REASONS if rule_id in hits]
