"""Read-only, cross-corpus checks. Run with the project's Python from any directory."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from review_mysql_sql_labels import read_votes
from superviz_observed_parameters import KEYWORDS, SQL_TOKENS


def json_lines(path):
    with path.open(encoding="utf-8-sig") as stream:
        for line in stream:
            yield json.loads(line)


def digest(text):
    return sha256(text.encode("utf-8")).hexdigest()


def tokens(sql):
    # Keep identifiers, literal contents and executable comments intact.
    result = []
    for token in SQL_TOKENS.finditer(sql):
        kind, value = token.lastgroup, token.group()
        if kind in {"space", "line_comment", "block_comment"}:
            continue
        if kind == "word" and value.upper() in KEYWORDS:
            value = value.upper()
        result.append((kind, value))
    if result and result[-1] == ("operator", ";"):
        result.pop()
    return tuple(result)


def recognizable_source(parts):
    # Four outcomes, including abstention. Inspect outer syntax, ignoring strings.
    words = [value.upper() if kind in {"word", "operator"} else "?" for kind, value in parts]
    if words and words[0] in {"GRANT", "REVOKE"}:
        return "privilege"
    if any(left == "FROM" and right.startswith("SAMPLE_") for left, right in zip(words, words[1:])):
        return "obfuscated"
    if re.search(r"\b(?:FROM|AS) \( SELECT\b", " ".join(words)):
        return "exfiltration"
    return "unknown"


def run():
    root = ROOT / "data/authored_mysql"
    report, exact_sources, normalized_sources = {}, defaultdict(set), defaultdict(set)
    for corpus in ("privilege", "exfiltration", "obfuscated"):
        base = root / corpus
        lineage = list(json_lines(base / "lineage.jsonl"))
        by_id = {row["record_id"]: row for row in lineage}
        assert len(by_id) == len(lineage)
        pairs, splits, recognized = defaultdict(list), {}, {}
        seen, by_form = set(), defaultdict(list)
        uppercase_counts = defaultdict(list)
        label_field = "obfuscated" if corpus == "obfuscated" else "sql_class"
        control = "0" if corpus == "obfuscated" else "legit"
        for split in ("train", "validation", "test"):
            labels, guess = Counter(), Counter()
            for row in json_lines(base / (split + ".jsonl")):
                rid, sql = row["record_id"], row["sql"]
                label = str(row[label_field])
                assert set(row) == {"record_id", "sql", label_field}
                assert sql.strip() and digest(sql) == rid and rid not in seen
                assert by_id[rid]["split"] == split
                seen.add(rid)
                pairs[by_id[rid]["pair_id"]].append((split, label))
                labels[label] += 1
                parts = tokens(sql)
                by_form[parts].append((split, label))
                exact_sources[rid].add(corpus)
                normalized_sources[parts].add(corpus)
                if corpus == "privilege":
                    uppercase_counts[split].append((sum(c.isupper() for c in sql), label == "privilege"))
                if label == control:
                    guess[recognizable_source(parts)] += 1
            splits[split], recognized[split] = dict(labels), dict(guess)
        assert seen == by_id.keys()
        assert all(len(p) == 2 and len({s for s, _ in p}) == 1 and len({v for _, v in p}) == 2
                   for p in pairs.values())
        report[corpus] = {
            "rows": len(seen), "pairs": len(pairs), "split_labels": splits,
            "distinct_token_sequences": len(by_form),
            "token_sequences_across_splits": sum(len({s for s, _ in rows}) > 1 for rows in by_form.values()),
            "token_sequences_with_both_labels": sum(len({v for _, v in rows}) > 1 for rows in by_form.values()),
            "source_guess_on_controls": recognized,
        }
        if uppercase_counts:
            train = uppercase_counts["train"]
            thresholds = range(max(n for n, _ in train) + 2)
            threshold = max(thresholds, key=lambda k: sum((n >= k) == label for n, label in train))
            report[corpus]["uppercase_only"] = {
                "threshold_from_train": threshold,
                "correct_on_test": sum((n >= threshold) == label for n, label in uppercase_counts["test"]),
                "test_rows": len(uppercase_counts["test"]),
            }
    votes = set(read_votes())
    cross = {
        "distinct_authored_ids": len(exact_sources),
        "ids_in_multiple_authored_corpora": sum(len(s) > 1 for s in exact_sources.values()),
        "normalized_sequences_in_multiple_authored_corpora": sum(len(s) > 1 for s in normalized_sources.values()),
        "superviz_reviewed_sha256": len(votes),
        "exact_authored_intersection_with_reviewed_superviz": len(votes & exact_sources.keys()),
    }
    cached = ROOT / ".local/sql_text_review_v1/input.jsonl"
    if cached.is_file():
        rows = list(json_lines(cached))
        assert len(rows) == len(votes) and {r["key"] for r in rows} == votes
        assert all(digest(r["sql"]) == r["key"] for r in rows)
        public_forms = {tokens(r["sql"]) for r in rows}
        cross["distinct_reviewed_superviz_token_sequences"] = len(public_forms)
        cross["normalized_intersection_with_reviewed_superviz"] = len(public_forms & normalized_sources.keys())
    report["cross_corpus"] = cross
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    run()
