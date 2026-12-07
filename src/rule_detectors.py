"""Explainable five-class decisions from the text of one MySQL statement or batch."""
import argparse
from dataclasses import asdict, dataclass
import json
import re

from mysql_regex_access import REASONS as ACCESS_REASONS, access_hits
from mysql_regex_obfuscation import REASONS as OBFUSCATION_REASONS, obfuscation_hits
from superviz_observed_parameters import SQL_TOKENS


VERSION = "mysql-regex-v3.1"
PRIORITY = ("obfuscated", "sqli", "privilege", "exfiltration")
SQLI_REASONS = {
    "sqli.conditional_delay": "Вызов задержки или измерения нагрузки встроен в условие либо вложенную выборку.",
    "sqli.character_probe": "Код символа извлекается из среза вложенной выборки и участвует в сравнении.",
    "sqli.error_probe": "Функция проверки получает составное значение из вложенной выборки.",
    "sqli.framed_result": "Вложенная выборка или ветвь объединения оформляет вычисляемое значение между двоичными маркерами.",
    "sqli.union_metadata": "Добавленная ветвь объединения строит результат из метаданных сервера.",
    "sqli.constant_predicate": "Добавленное сравнение констант делает дизъюнкцию истинной или конъюнкцию ложной.",
}
RULE_REASONS = {**OBFUSCATION_REASONS, **SQLI_REASONS, **ACCESS_REASONS}
NO_MATCH_REASON = "Ни одно правило для четырёх выделенных классов не сработало."

# Match only executable syntax. Placeholders cannot collide with SQL words.
LITERAL = {"number": ":n", "hex": ":h", "string": ":s", "double_string": ":s"}
CALL_DELAY = re.compile(r"\b(?:SLEEP|BENCHMARK) \(")
CONDITIONAL = re.compile(r"\b(?:IF \(|WHEN\b|WHERE\b|HAVING\b)")
NESTED_SELECT = re.compile(r"\( SELECT\b")
CHARACTER = re.compile(r"\b(?:ORD|ASCII) \( (?:MID|SUBSTR|SUBSTRING|LEFT) \(")
COMPARISON = re.compile(r"(?:^| )(?:=|<>|!=|>|<|>=|<=)(?: |$)")
ERROR_FUNCTION = re.compile(r"\b(?:GTID_SUBSET|UPDATEXML|EXTRACTVALUE) \(")
UNION_BRANCH = re.compile(r"\bUNION (?:ALL |DISTINCT )?SELECT\b")
METADATA = re.compile(r"\b(?:CURRENT_USER|DATABASE|VERSION) \( \)|@ @ (?:VERSION|HOSTNAME)\b")
LITERAL_EQUALITY = re.compile(r" (?:OR|AND) (?:\( )*(:[nsh]) = \1(?: |$)")
FRAMED_START = re.compile(r"\bCONCAT \( :h ,")


@dataclass(frozen=True)
class Decision:
    label: str
    rule_id: str | None
    matched: bool
    all_hits: tuple[str, ...]
    reason: str


def _tokens(sql):
    """Keep data literals typed and preserve executable MySQL comment bodies."""
    for token in SQL_TOKENS.finditer(sql):
        kind, value = token.lastgroup, token.group()
        if kind in {"space", "block_comment", "line_comment"}:
            continue
        if kind == "exec_comment":
            # Optimizer hints change the execution plan. The other MySQL form
            # contains conditional SQL with an optional server version number.
            if value.startswith("/*!"):
                body = re.sub(r"^/\*!(?:\d{5,6}\b)?", "", value).removesuffix("*/")
                for part in SQL_TOKENS.finditer(body):
                    if part.lastgroup not in {"space", "block_comment", "line_comment", "exec_comment"}:
                        yield part.lastgroup, part.group()
            continue
        yield kind, value


def _contains_framed_result(words):
    """Find a computed CONCAT argument between two literal marker arguments."""
    # Each entry is None for an unrelated call or a flag for whether a candidate
    # contains a computed argument. Inspect each parenthesis only once.
    calls = []
    for i, word in enumerate(words):
        if word == "(":
            if calls and calls[-1] is not None:
                calls[-1] = True
            candidate = i > 0 and words[i-1] == "CONCAT" and words[i+1:i+3] == [":h", ","]
            calls.append(False if candidate else None)
        elif word == ")" and calls:
            computed = calls.pop()
            if computed and words[i-2:i] == [",", ":h"]:
                return True
    return False


def _forces_predicate(tokens, words):
    terminators = {")", "AND", "OR", "LIMIT", "GROUP", "ORDER", "HAVING", "UNION"}
    for i, word in enumerate(words):
        if word not in {"OR", "AND"}:
            continue
        j = i + 1
        while j < len(words) and words[j] == "(":
            j += 1
        if (j + 2 >= len(words) or tokens[j][0] not in LITERAL or words[j+1] != "="
                or (j + 3 < len(words) and words[j+3] not in terminators)):
            continue
        left, right = tokens[j], tokens[j+2]
        if word == "OR" and left == right:
            return True
        if word == "AND" and left[0] == right[0] == "number":
            a, b = left[1].lstrip("0") or "0", right[1].lstrip("0") or "0"
            # Common application guards compare 0 and 1. Restrict the
            # contradiction rule to different non-Boolean integer constants.
            if a.isdecimal() and b.isdecimal() and not {a, b} & {"0", "1"} and a != b:
                return True
    return False


def _sqli_hits(tokens):
    words = [LITERAL.get(kind, text.upper() if kind in {"word", "operator"} else ":id")
             for kind, text in tokens]
    syntax = " ".join(words)
    hits = []
    if CALL_DELAY.search(syntax) and (CONDITIONAL.search(syntax) or NESTED_SELECT.search(syntax)):
        hits.append("sqli.conditional_delay")
    if CHARACTER.search(syntax) and NESTED_SELECT.search(syntax) and COMPARISON.search(syntax):
        hits.append("sqli.character_probe")
    if ERROR_FUNCTION.search(syntax) and "CONCAT (" in syntax and NESTED_SELECT.search(syntax):
        hits.append("sqli.error_probe")
    if (FRAMED_START.search(syntax) and (NESTED_SELECT.search(syntax) or UNION_BRANCH.search(syntax))
            and _contains_framed_result(words)):
        hits.append("sqli.framed_result")
    if any(METADATA.search(branch) for branch in UNION_BRANCH.split(syntax)[1:]):
        hits.append("sqli.union_metadata")
    if CONDITIONAL.search(syntax) and LITERAL_EQUALITY.search(" " + syntax) and _forces_predicate(tokens, words):
        hits.append("sqli.constant_predicate")
    return hits


def classify(sql):
    if not isinstance(sql, str) or not sql.strip():
        raise ValueError("Expected a non-empty MySQL text")
    hits = []
    statement = []
    # Keep unrelated operations in a batch from forming a single signature.
    for token in _tokens(sql):
        if token != ("operator", ";"):
            statement.append(token)
            continue
        if statement:
            hits.extend(_statement_hits(statement))
            statement = []
    if statement:
        hits.extend(_statement_hits(statement))
    if not hits:
        return Decision("legit", None, False, (), NO_MATCH_REASON)
    present = set(hits)
    ordered = tuple(rule for label in PRIORITY for rule in RULE_REASONS
                    if rule in present and rule.partition(".")[0] == label)
    first = ordered[0]
    return Decision(first.partition(".")[0], first, True, ordered, RULE_REASONS[first])


def _statement_hits(tokens):
    return [*obfuscation_hits(tokens), *_sqli_hits(tokens), *access_hits(tokens)]


def predict(queries):
    return [classify(sql).label for sql in queries]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sql", required=True, help="MySQL text to classify")
    print(json.dumps(asdict(classify(parser.parse_args().sql)), ensure_ascii=False))
