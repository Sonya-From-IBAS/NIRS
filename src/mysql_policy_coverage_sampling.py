"""Choose original events from the registered training release for the policy-format pilot."""
from collections import defaultdict
from itertools import product

from mysql_corpus_design import token
from mysql_policy_coverage_rule import SUPPORTED_RULES
from mysql_study_training_features import study_contract_key, study_features, training_contracts
from mysql_study_transfer_candidates import observation_flags


SAMPLING_SEED = "mysql-policy-coverage-pilot-v1"
EFFECTS = ("privilege", "exfiltration")
CATEGORIES = ("controlled", "ordinary_fault", "legit")


def seed_category(row):
    ref = row["study_reference"]
    target, cause = row["target"], ref["cause"]
    if target == "legit" and cause in {"unchanged", "technical_fault"}:
        return "legit"
    if target == "obfuscated" and cause == "controlled":
        return "controlled"
    if target == ref["underlying_effect"] and cause == "technical_fault":
        return "ordinary_fault"
    return None


def _candidates(rows, contracts):
    routes = defaultdict(lambda: defaultdict(list))
    groups, seen = set(), set()
    for row in rows:
        ref, raw = row["study_reference"], row["input"]
        if ref["role"] != "train" or row["id"] in seen:
            raise ValueError("Sampling requires unique training events")
        seen.add(row["id"])
        if not row["group"].startswith("ctx/"):
            continue
        group = row["group"]
        groups.add(group)
        if group != "ctx/" + ref["group"] or ref["id"] != row["id"] or ref["target"] != row["target"]:
            raise ValueError("Training row and reference disagree")
        if ref["availability"] != "full" or ref["witness_group"]:
            continue
        category, effect = seed_category(row), ref["underlying_effect"]
        operation = study_contract_key(raw)
        contract = contracts.get(operation)
        if not category or effect not in EFFECTS or not contract or contract["rule"] not in SUPPORTED_RULES:
            continue
        if observation_flags(raw) != (1, 1):
            continue
        facts = study_features(raw, contract)
        if row["study_features"] != facts:
            raise ValueError("Stored and recomputed observations disagree")
        if not all(facts["reference." + k] for k in ("mandate_known", "stage_known", "representation_known")):
            continue
        if (facts["reference.outside_mandate"] != (category != "legit")
                or facts["reference.effect_report"] != (effect == "exfiltration")
                or facts["reference.effect_entitlement"] != (effect == "privilege")):
            raise ValueError("Trusted policy or operation effect disagrees with training reference")
        # The registered adapter accepts empty member lists, but the pilot's alternate
        # serialization requires an explicit operand. All other shapes were verified above.
        if contract["rule"] == "membership" and not raw["policy"][contract["policy_key"]]:
            continue
        routes[group, effect, operation][category].append(row)
    if len(groups) != 4:
        raise ValueError(f"Expected four training context groups, found {len(groups)}")
    return sorted(groups), routes


def _lineage(ref):
    sources = {ref["source_id"], ref["input_source_id"]}
    if ref["source_parent_id"] is not None:
        sources.add(ref["source_parent_id"])
    return sources


def _triplet(candidates, benign_cause, used_sources, used_pairs, rank):
    pools = []
    for category in CATEGORIES:
        eligible = []
        for row in candidates[category]:
            ref = row["study_reference"]
            if (not _lineage(ref).isdisjoint(used_sources) or ref["pair"] in used_pairs
                    or (category == "legit" and ref["cause"] != benign_cause)):
                continue
            eligible.append(row)
        pools.append(sorted(eligible, key=lambda row: (rank(category, row["id"]), row["id"])))
    # Prefer the same stage and visible discrepancy for the two prohibited events.
    # This blocks a shortcut where all controlled changes appear at a different stage.
    first = None
    for rows in product(*pools):
        refs = [row["study_reference"] for row in rows]
        lineages = [_lineage(ref) for ref in refs]
        if (len({ref["pair"] for ref in refs}) != 3
                or len(set.union(*lineages)) != sum(map(len, lineages))):
            continue
        if first is None:
            first = rows
        if all(refs[0][key] == refs[1][key] for key in ("stage", "change")):
            return rows
    return first


def select_training_seeds(rows, contracts=None):
    """Return 24 unchanged original rows. Reference causes stratify sampling only."""
    contracts = training_contracts() if contracts is None else contracts
    groups, routes = _candidates(rows, contracts)
    selected, used_sources, used_pairs = [], set(), set()
    for group_index, group in enumerate(groups):
        for effect_index, effect in enumerate(EFFECTS):
            benign = "technical_fault" if group_index % 2 == effect_index else "unchanged"

            def rank(*values):
                return token(SAMPLING_SEED, group, effect, *values)

            operations = [op for g, e, op in routes if (g, e) == (group, effect)]
            # Use a ceiling on the two privilege strata where all three outcomes
            # support it. Use membership in the other six complete route triples.
            operations.sort(key=lambda op: (contracts[op]["rule"] != "ceiling", rank(*op), op))
            for operation in operations:
                triple = _triplet(routes[group, effect, operation], benign, used_sources, used_pairs, rank)
                if triple:
                    selected.extend(triple)
                    for row in triple:
                        used_sources.update(_lineage(row["study_reference"]))
                    used_pairs.update(row["study_reference"]["pair"] for row in triple)
                    break
            else:
                raise ValueError(f"No complete eligible operation for {group} / {effect} / {benign}")
    return selected
