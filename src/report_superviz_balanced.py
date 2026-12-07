"""Audit the selected public v3 population; output aggregates only, with no SQL or model fitting.

Length and syntax shortcuts use the fixed validation partition and assign larger values
to SQLi. Selection and grouping are already frozen. A masked form uses the project's
MySQL lexer with query-local identifiers and typed literal placeholders.
"""
import argparse
from collections import Counter, defaultdict
from itertools import combinations
import json
from math import ceil
from operator import itemgetter
from pathlib import Path
from statistics import median

from sklearn.metrics import roc_auc_score

from assemble_mysql_sql_v2 import digest, lines, normalized_key
from mysql_release_features import COMMENT_TYPES
from storage import ROOT
from superviz26_balanced_select import json_file
from superviz26_matched_controls import paired_by_length
from superviz_observed_parameters import SQL_TOKENS
from train_mysql_grouped import masked_text


LOCAL = ROOT / ".local/superviz26_balanced"
OUT = ROOT / "results/mysql_superviz_balanced/eda.json"
SPLITS = ("train", "validation", "diagnostic")
LABELS = ("legit", "sqli")


def describe(data):
    ordered = sorted(data)
    if not ordered:
        return {"rows": 0}
    return {"rows": len(ordered), "min": ordered[0], "p10": ordered[ceil(.1 * len(ordered)) - 1],
            "median": median(ordered), "p90": ordered[ceil(.9 * len(ordered)) - 1], "max": ordered[-1]}


def load_public(chosen_path, bundle_path):
    metrics = {}
    for row in lines(bundle_path):
        if row["source"] == "superviz26" and row["split"] != "transfer":
            key = row["sql_sha256"]
            if key in metrics or digest(row["sql_text"]) != key:
                raise ValueError("Invalid bundle key or repeated public record")
            metrics[key] = row
    records = []
    for candidate in lines(chosen_path):
        key = candidate["sql_sha256"]
        row = metrics.pop(key)
        if (row["sql_text"] != candidate["sql_text"] or row["sql_class"] != candidate["source_label"]
                or any(row[k] != candidate[k] for k in ("split", "source_id", "group_id"))
                or digest(candidate["template_sql"]) != candidate["template_sha256"]):
            raise ValueError("The chosen source record disagrees with its template or the release")
        f = row["features"]
        label = candidate["source_label"]
        campaign = candidate.get("campaign_id")
        has_campaign = campaign is not None and str(campaign).strip() != ""
        operation = (candidate["domain"], candidate["template_id"])
        comment_count = sum(f[k] for k in ("line_comments", "block_comments", "conditional_comments", "optimizer_hints"))
        records.append({
            "exact": key, "normalized": normalized_key(row["sql_text"]), "mask": digest(masked_text(row["sql_text"])),
            "source_id": row["source_id"], "split": row["split"], "label": label, "group": row["group_id"],
            "operation": operation, "domain": candidate["domain"], "template": candidate["template_sha256"],
            "normalized_template": normalized_key(candidate["template_sql"]),
            "campaign": campaign if has_campaign else None,
            "operation_campaign": (*operation, campaign) if has_campaign else None,
            "verb": f["command"], "chars": len(row["sql_text"]), "tokens": f["tokens"],
            "qa": f["qa_parse_status"], "comments": comment_count,
            "delimiters": f["delimiter_tokens"], "unpaired_quotes": f["unpaired_quote_tokens"],
            "quoted_literals": f["single_quoted_literals"] + f["double_quoted_literals"],
            "screen_mechanisms": len(candidate["mechanisms"]), "review_reason": candidate["review_reason"],
            "prior_ballot": candidate["previous_ballot"],
        })
    if metrics or len(records) != 4000 or Counter(r["label"] for r in records) != {"legit": 2000, "sqli": 2000}:
        raise ValueError("The 4,000 balanced public rows must agree between chosen and release files")
    return records


def split_overlap(parts, field):
    sets = {split: {r[field] for r in rows if r[field] is not None} for split, rows in parts.items()}
    return {
        "distinct_total": len(set.union(*sets.values())),
        "distinct_by_split": {s: len(keys) for s, keys in sets.items()},
        "rows_with_missing_key": {s: sum(r[field] is None for r in rows) for s, rows in parts.items()},
        "shared_distinct": {f"{a}__{b}": len(sets[a] & sets[b]) for a, b in combinations(SPLITS, 2)},
    }


def shape_report(records, parts):
    counts = defaultdict(Counter)
    for row in records:
        counts[row["mask"]][row["label"]] += 1
    conflicts = [c for c in counts.values() if len(c) > 1]
    train_shapes = {r["mask"] for r in parts["train"]}
    return {
        "distinct": len(counts),
        "repeated_shapes": sum(c.total() > 1 for c in counts.values()),
        "rows_in_repeated_shapes": sum(c.total() for c in counts.values() if c.total() > 1),
        "max_rows_per_shape": max(c.total() for c in counts.values()),
        "opposite_label_shapes": len(conflicts),
        "rows_in_opposite_label_shapes": {label: sum(c[label] for c in conflicts) for label in LABELS},
        "evaluation_rows_in_train_shapes": {
            part: {label: sum(r["mask"] in train_shapes for r in parts[part] if r["label"] == label)
                   for label in LABELS} for part in ("validation", "diagnostic")},
    }


def by_class(rows):
    results = {}
    for label in LABELS:
        selected = [r for r in rows if r["label"] == label]
        results[label] = {
            "rows": len(selected), "verb": dict(Counter(r["verb"] for r in selected)),
            "ast_coverage": dict(Counter(r["qa"] for r in selected)),
            "chars": describe(r["chars"] for r in selected), "tokens": describe(r["tokens"] for r in selected),
            "rows_with_nonzero_signals": {field: sum(r[field] > 0 for r in selected)
                                         for field in ("comments", "delimiters", "unpaired_quotes", "quoted_literals",
                                                       "screen_mechanisms")},
        }
    return results


def operation_balance(parts):
    result = {}
    for part, rows in parts.items():
        counts = defaultdict(Counter)
        for row in rows:
            counts[row["operation"]][row["label"]] += 1
        gaps = [abs(c["legit"] - c["sqli"]) for c in counts.values()]
        result[part] = {
            "operations": len(counts), "both_labels": sum(len(c) == 2 for c in counts.values()),
            "unbalanced_operations": sum(gap > 0 for gap in gaps), "max_absolute_label_gap": max(gaps),
            "rows_per_operation": describe(c.total() for c in counts.values()),
        }
    return result


def prior_overlap(records, base_path):
    current = {r["exact"]: r for r in records}
    normalized = {r["normalized"] for r in records}
    recovered, normalized_records = [], 0
    for old in lines(base_path):
        if old["source"] != "superviz26" or old["split"] == "transfer":
            continue
        if normalized_key(old["sql_text"]) in normalized:
            normalized_records += 1
        if old["sql_sha256"] in current:
            row = current[old["sql_sha256"]]
            recovered.append((old["split"], row["split"], old["sql_class"] == row["label"]))
    return {
        "old_rows_matching_normalized_sql": normalized_records, "exact_matches": len(recovered),
        "different_classes_at_equal_sql": sum(not agrees for _, _, agrees in recovered),
        "old_to_new_split_exact": dict(Counter(f"{a}__{b}" for a, b, _ in recovered)),
    }


def length_matched_controls(records, parts):
    """Make disjoint maximum-cardinality caliper matches, ordered by length then SQL SHA."""
    manifest = {"columns": ["sqli_sha256", "legit_sha256"],
                "selected_sql_sha256": digest("\n".join(sorted(r["exact"] for r in records))),
                "pairs": {}}
    stats = {}
    for split in ("validation", "diagnostic"):
        operations = defaultdict(lambda: defaultdict(list))
        available = Counter()
        for row in parts[split]:
            if row["comments"] == 0:
                available[row["label"]] += 1
                operations[row["operation"]][row["label"]].append(row)
        pairs, ratios, matched_groups, matched_operations = [], [], set(), set()
        for operation, by_label in sorted(operations.items()):
            for a, b in paired_by_length(by_label["sqli"], by_label["legit"],
                                         text_length=itemgetter("chars"), row_key=itemgetter("exact")):
                if a["group"] != b["group"]:
                    raise ValueError("An operation belongs to multiple source groups")
                pairs.append([a["exact"], b["exact"]])
                ratios.append(max(a["chars"], b["chars"]) / min(a["chars"], b["chars"]))
                matched_groups.add(a["group"])
                matched_operations.add(operation)
        if len({key for pair in pairs for key in pair}) != 2 * len(pairs):
            raise ValueError("A stress-control SQL was reused")
        manifest["pairs"][split] = sorted(pairs)
        stats[split] = {
            "rows_by_label": dict(Counter(r["label"] for r in parts[split])),
            "no_comment_rows_by_label": {label: available[label] for label in LABELS},
            "matched_pairs": len(pairs), "matched_operations": len(matched_operations),
            "matched_groups": len(matched_groups), "longer_to_shorter_char_ratio": describe(ratios),
        }
    fingerprint = digest(json.dumps(manifest, sort_keys=True, separators=(",", ":"), ensure_ascii=False))
    manifest["manifest_sha256"] = fingerprint
    return {"max_length_ratio": 1.25, "manifest_sha256": fingerprint, "splits": stats}, manifest


def eligible_controls(path, selection):
    totals, commented = Counter(), Counter()
    candidates = defaultdict(lambda: defaultdict(list))
    labels = defaultdict(Counter)
    old_assignments = {}
    for row in lines(path):
        label = row["source_label"]
        operation = row["domain"], row["template_id"]
        totals[label] += 1
        labels[operation][label] += 1
        if row.get("fixed_split"):
            old_assignments[operation] = row["fixed_split"]
        if any(token.lastgroup in COMMENT_TYPES for token in SQL_TOKENS.finditer(row["sql_text"])):
            commented[label] += 1
        else:
            candidates[operation][label].append((len(row["sql_text"]), row["sql_sha256"]))
    assignments = {r["operation"]: r["split"] for r in selection}
    quotas = Counter(r["operation"] for r in selection if r["label"] == "sqli")
    by_operation = {}
    summary = defaultdict(Counter)
    for operation in sorted(labels):
        by_label = candidates[operation]
        capacity = sum(1 for _ in paired_by_length(by_label["sqli"], by_label["legit"],
                                                   text_length=itemgetter(0), row_key=itemgetter(1)))
        split = assignments.get(operation, old_assignments.get(operation, "unassigned"))
        detail = {"split": split, "eligible": dict(labels[operation]), "sqli_without_comments": len(by_label["sqli"]),
                  "legit_without_comments": len(by_label["legit"]), "max_pairs": capacity,
                  "selected_per_label": quotas[operation],
                  "pairs_at_one_third_of_selected_quota": min(capacity, quotas[operation] // 3)}
        by_operation[digest(json.dumps(operation, ensure_ascii=False))] = detail
        summary[split].update({"operations": 1, "operations_with_pairs": int(capacity > 0),
                               "max_pairs": capacity, "pairs_at_one_third_of_selected_quota": detail["pairs_at_one_third_of_selected_quota"]})
    counts = {label: {"eligible_rows": totals[label], "rows_with_comments": commented[label]} for label in LABELS}
    return counts, {"per_split": dict(summary), "per_operation_by_fingerprint": by_operation}


def report(chosen_path, bundle_path, base_path=None, pairs_path=None):
    records = load_public(chosen_path, bundle_path)
    parts = {part: [r for r in records if r["split"] == part] for part in SPLITS}
    if any(not rows for rows in parts.values()) or sum(map(len, parts.values())) != len(records):
        raise ValueError("Expected three nonempty development partitions")
    validation = parts["validation"]
    binary = [r["label"] == "sqli" for r in validation]
    result = {
        "rows": len(records), "by_label": by_class(records), "partitions": {s: by_class(rows) for s, rows in parts.items()},
        "operation_balance": operation_balance(parts),
        "overlap": {field: split_overlap(parts, field) for field in (
            "exact", "normalized", "source_id", "mask", "group", "operation", "template", "normalized_template",
            "domain", "campaign", "operation_campaign")},
        "masked_shapes": shape_report(records, parts),
        "admission": {label: {
            "selection_by_rule": dict(Counter(r["review_reason"] for r in records if r["label"] == label)),
            "selected_with_prior_ballot": sum(r["prior_ballot"] for r in records if r["label"] == label),
        } for label in LABELS},
        "validation_auc_larger_value_is_sqli": {field: float(roc_auc_score(binary, [r[field] for r in validation]))
                                               for field in ("chars", "tokens", "comments", "delimiters", "unpaired_quotes")},
    }
    if base_path is not None and base_path.is_file():
        result["overlap_with_v2_public"] = prior_overlap(records, base_path)
    screening = chosen_path.with_name("screening.json")
    if screening.is_file():
        counts = json.loads(screening.read_bytes())
        result["screening_denominators"] = {
            "source_occurrences": counts["counts"]["input"],
            "distinct_normalized_before_semantic_review": counts["normalized_unique"],
            "eligible_after_source_filters_and_static_review": counts["eligible"],
        }
    eligible = chosen_path.with_name("eligible.jsonl")
    if eligible.is_file():
        comments, capacity = eligible_controls(eligible, records)
        result["comments_before_balanced_sampling"] = comments
        result["eligible_no_comment_length_capacity"] = capacity
    result["within_operation_no_comment_length_control"], manifest = length_matched_controls(records, parts)
    if pairs_path is not None:
        json_file(pairs_path, manifest)
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--chosen", type=Path, default=LOCAL / "chosen.jsonl")
    cli.add_argument("--bundle", type=Path, default=LOCAL / "bundle.jsonl")
    cli.add_argument("--base", type=Path, default=ROOT / ".local/mysql_sql_only_v2/bundle.jsonl")
    cli.add_argument("--out", type=Path, default=OUT)
    cli.add_argument("--paired-ids", type=Path, help="frozen stress control SHA list; defaults beside EDA output")
    args = cli.parse_args()
    result = report(args.chosen, args.bundle, args.base, args.paired_ids or args.out.with_name("stress_pairs.json"))
    json_file(args.out, result)
    print(f"Audited {result['rows']} public rows. Wrote {args.out}")
