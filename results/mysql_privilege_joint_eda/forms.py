"""Measure overlap of normalized single-query operation signatures across fixed splits."""
from collections import Counter, defaultdict


SCENARIOS = ("readonly", "delegation", "scope")
LEVELS = ("policy", "right_levels", "field_structure", "full_structure")


def signatures(action):
    rights = tuple(sorted(action.rights))
    policy = (action.verb, action.scope, tuple(name for name, _ in rights), action.option)
    right_levels = (policy, tuple(name for name, columns in rights if columns))
    membership = defaultdict(list)
    for right, columns in rights:
        for column in columns or ():
            membership[column].append(right)
    # Keep how many columns have each combination of rights, without retaining their names.
    column_groups = tuple(sorted(tuple(group) for group in membership.values()))
    field_structure = (right_levels, column_groups, len(action.roles))
    return dict(policy=policy, right_levels=right_levels, field_structure=field_structure,
                full_structure=(field_structure, len(action.recipients)))


def compare(reference, observed, level):
    lookup = defaultdict(set)
    for row, keys in reference:
        lookup[keys[level]].add(row.label)
    observed_keys = {keys[level] for _, keys in observed}
    covered = Counter(row.label for row, keys in observed if keys[level] in lookup)
    correct = sum(lookup.get(keys[level]) == {row.label} for row, keys in observed)
    return {
        "reference_forms": len(lookup), "observed_forms": len(observed_keys),
        "shared_forms": len(observed_keys.intersection(lookup)),
        "total": len(observed), "matched": sum(covered.values()),
        "matched_legit": covered["legit"], "matched_privilege": covered["privilege"],
        "unambiguous_correct": correct,
        "conflicting_reference_forms": sum(len(labels) > 1 for labels in lookup.values()),
    }


def old_holdout(train, heldout, level):
    """Find old holdout rows whose form first appears when new training data are included."""
    own = {keys[level] for row, keys in train if row.scenario == "readonly"}
    merged = {keys[level] for _, keys in train}
    old = [(row, keys[level]) for row, keys in heldout if row.scenario == "readonly"]
    added = [row for row, form in old if form in merged and form not in own]
    widths = Counter(len({col for _, cols in row.action.rights for col in cols or ()}) for row in added)
    return {
        "total": len(old), "seen_in_original_train": sum(form in own for _, form in old),
        "seen_in_merged_train": sum(form in merged for _, form in old),
        "newly_covered_by_label": dict(Counter(row.label for row in added)),
        "newly_covered_by_number_of_columns": dict(sorted(widths.items())),
    }


def projected_ceiling(test, omitted):
    """Best possible score if a test oracle can label each projected policy key separately."""
    slots = ("verb", "scope", "rights", "option")
    groups = defaultdict(Counter)
    for row, keys in test:
        kept = tuple(value for name, value in zip(slots, keys["policy"]) if name not in omitted)
        groups[kept][row.label] += 1
    mixed = [counts for counts in groups.values() if len(counts) > 1]
    return {"total": len(test), "forms": len(groups), "ambiguous_forms": len(mixed),
            "ambiguous_rows": sum(sum(counts.values()) for counts in mixed),
            "max_correct": sum(max(counts.values()) for counts in groups.values())}


def run(rows):
    """Return JSON-ready counts. Input predictions and stored shape IDs are never read."""
    entries = [(r, signatures(r.action)) for r in rows]
    splits = {s: [entry for entry in entries if entry[0].split == s]
              for s in ("train", "validation", "test")}
    train, test = splits["train"], splits["test"]
    fixed = {}
    old_overlap = {}
    for name in ("validation", "test"):
        holdout = splits[name]
        fixed[name] = {level: compare(train, holdout, level) for level in LEVELS}
        old_overlap[name] = {level: old_holdout(train, holdout, level)
                             for level in ("field_structure", "full_structure")}
    omitted_scenario = {}
    for scenario in SCENARIOS:
        other_train = [entry for entry in train if entry[0].scenario != scenario]
        target_test = [entry for entry in test if entry[0].scenario == scenario]
        omitted_scenario[scenario] = compare(other_train, target_test, "policy")
    return {
        "distinct_forms_in_corpus": {level: len({keys[level] for _, keys in entries}) for level in LEVELS},
        "fixed_holdout": fixed, "original_holdout_after_merge": old_overlap,
        "lookup_on_excluded_scenario": omitted_scenario,
        "test_oracle_if_hidden": {name: projected_ceiling(test, [name])
                                  for name in ("verb", "scope", "rights", "option")},
    }
