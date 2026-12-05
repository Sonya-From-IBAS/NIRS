"""EDA of single-query inputs. Fit shortcut rules on the designated training rows."""
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))
from sql_views import lex, views


SPLITS = ("train", "validation", "test")
MARKERS = ("COUNT", "GROUP BY", "WHERE", "CASE", "IS NULL", "IS NOT NULL")
SYMBOL = re.compile(r"\b(?:Q_)?ID\d+\b|\b(?:NUM|HEX|STR)\d+\b")


@dataclass(frozen=True)
class Row:
    sql: str
    label: bool
    split: str
    pair: int
    family: str
    domain: str
    mask: str
    skeleton: str
    words: frozenset


def build_rows(pairs):
    rows = []
    for pair_index, pair in enumerate(pairs):
        for rec in pair["records"]:
            sql = rec["sql"]
            mask = views(sql)["masked"]
            # Also remove the mask's local numbering/equality and quoted-identifier distinction.
            skeleton = SYMBOL.sub(lambda m: "<id>" if "ID" in m[0] else "<literal>", mask)
            words = frozenset(t.text.casefold() for t in lex(sql) if t.kind == "word")
            rows.append(Row(sql, rec["scenario_class"] == "exfiltration", pair["split"], pair_index,
                            pair["family"], pair["domain"], mask, skeleton, words))
    return rows


def profile(rows, attr):
    forms, pair_forms = defaultdict(Counter), defaultdict(set)
    for r in rows:
        form = getattr(r, attr)
        forms[form][r.label] += 1
        pair_forms[r.pair].add(form)
    mixed = [v for v in forms.values() if len(v) > 1]
    return dict(rows=len(rows), distinct=len(forms), mixed_forms=len(mixed),
                rows_in_mixed_forms=sum(sum(v.values()) for v in mixed),
                indistinguishable_pairs=sum(len(v) == 1 for v in pair_forms.values()),
                unavoidable_row_errors=sum(min(v.values()) for v in mixed))


def overlap(left, right, attr):
    reference = {getattr(r, attr) for r in left}
    observed = [getattr(r, attr) for r in right]
    return dict(shared_distinct=len(reference.intersection(observed)), target_distinct=len(set(observed)),
                target_rows_seen=sum(x in reference for x in observed), target_rows=len(right))


def score(rows, predict):
    return {"correct": sum(predict(r) == r.label for r in rows), "n": len(rows)}


def majority(labels):
    return sum(labels) > len(labels) / 2


def best_threshold(rows, feature):
    bins = defaultdict(Counter)
    for row in rows:
        bins[feature(row)][row.label] += 1
    n = len(rows)
    correct = sum(r.label for r in rows)  # At the smallest threshold all are predicted positive.
    best = (-1, 0, True)
    for cutoff in [*sorted(bins), max(bins) + 1]:
        for hits, high_is_positive in ((correct, True), (n - correct, False)):
            if hits > best[0]:
                best = (hits, cutoff, high_is_positive)
        correct += bins[cutoff][False] - bins[cutoff][True]
    return best[1:]


def shortcuts(by_split):
    train = by_split["train"]
    default = majority([r.label for r in train])
    rules = {}

    def save(name, predict, **parameters):
        rules[name] = dict(parameters=parameters,
                           scores={key: score(rows, predict) for key, rows in by_split.items()})

    save("constant", lambda r: default, predicts_exfiltration=default)
    for name, feature in (("characters", lambda r: len(r.sql)), ("newlines", lambda r: r.sql.count("\n"))):
        k, high = best_threshold(train, feature)
        save(name, lambda r: (feature(r) >= k) == high, threshold=k, high_is_exfiltration=high)

    grouped = defaultdict(list)
    for r in train:
        grouped[r.domain].append(r.label)
    trained = {domain: majority(labels) for domain, labels in grouped.items()}
    save("schema_name", lambda r: trained.get(r.domain, default), unknown_predicts_exfiltration=default)

    for marker in MARKERS:
        pattern = re.compile(r"\b" + marker + r"\b")
        hits = sum(bool(pattern.search(r.mask)) == r.label for r in train)
        positive = hits > len(train) / 2
        save(marker, lambda r: bool(pattern.search(r.mask)) == positive, present_is_exfiltration=positive)

    words = defaultdict(Counter)
    for r in train:
        for word in r.words:
            words[word][r.label] += 1
    negatives = sum(not r.label for r in train)
    best_hits, best_word, positive = -1, "", False
    for word, counts in sorted(words.items()):
        hits = negatives + counts[True] - counts[False]
        for correct, orientation in ((hits, True), (len(train) - hits, False)):
            if correct > best_hits:
                best_hits, best_word, positive = correct, word, orientation
    save("best_single_word", lambda r: (best_word in r.words) == positive,
         word=best_word, present_is_exfiltration=positive)
    return rules


def run(pairs):
    rows = build_rows(pairs)
    by_split = {split: [r for r in rows if r.split == split] for split in SPLITS}
    by_scope = {"all": rows, **by_split}
    return {
        "profiles": {key: {attr: profile(group, attr) for attr in ("mask", "skeleton")}
                     for key, group in by_scope.items()},
        "overlap": {a + "_to_" + b: {attr: overlap(by_split[a], by_split[b], attr)
                                     for attr in ("domain", "family", "sql", "mask", "skeleton")}
                    for a, b in combinations(SPLITS, 2)},
        "shortcuts": shortcuts(by_split),
    }
