"""Operation-level MySQL splits for training from scratch on familiar applications."""
from collections import Counter, defaultdict
from hashlib import sha256
import json

from select_superviz_training import APPLICATIONS, LABELS, round_robin
from split_protocol import UnionFind


SEED = "nirs-superviz26-within-application-v3"
PARTS = ("train", "validation", "test")
DEFAULT_PAIRS_PER_APP = {"train": 350, "validation": 75, "test": 75}
HASHES = ("sha", "lex", "shape")


def _rank(value):
    return sha256((SEED + "\0" + value).encode()).hexdigest(), value


def _operation(row):
    return row["application"], row["operation"]


def _keys(row):
    yield ("operation", *_operation(row))
    if row["campaign"]:
        # Superviz assigns campaign numbers separately inside each domain.
        yield ("campaign", row["application"], row["campaign"])
    for kind in HASHES:
        for column in ("sql_", "template_"):
            yield kind, row[column+kind]


def _components(rows):
    # Construct the graph on the entire two-domain inventory, before sampling,
    # so unselected rows still bridge operations with shared fingerprints.
    operations = sorted({_operation(r) for r in rows})
    indices = {op:i for i,op in enumerate(operations)}
    uf = UnionFind(len(operations))
    owners = {}
    for row in rows:
        index = indices[_operation(row)]
        for key in _keys(row):
            uf.union(index, owners.setdefault(key, index))
    connected = defaultdict(list)
    for op,index in indices.items():
        connected[uf.find(index)].append(op)
    groups = {}
    for ops in connected.values():
        encoded = json.dumps(ops, ensure_ascii=False, separators=(",",":")).encode()
        group = "svop_" + sha256(encoded).hexdigest()
        groups.update((op, group) for op in ops)
    return groups


def _candidate_pools(rows, previous, conflicts, excluded_fingerprints):
    # All rows in the historical training partition are protected, including
    # rows that were not selected for v2. Labels play no part in this boundary.
    training = [r for r in rows if r["previous_role"] == "train" or r["id"] in previous]
    historical_keys = {key for r in training for key in _keys(r)}
    candidates = {"train": {}, "holdout": {}}
    for row in sorted(rows, key=lambda r:(r["previous_role"] != "unused_reservoir", _rank(r["id"]))):
        if row["sql_sha"] in conflicts or not excluded_fingerprints.isdisjoint(_keys(row)):
            continue
        if row["previous_role"] == "train":
            pool = candidates["train"]
        elif (row["previous_role"] in ("calibration", "unused_reservoir")
              and row["id"] not in previous
              and all(row.get(field) not in (True, "1", "True") for field in ("evaluated_in_db","evaluated_any_release"))
              and historical_keys.isdisjoint(_keys(row))):
            pool = candidates["holdout"]
        else:
            continue
        pool.setdefault(row["sql_sha"], row)
    available = {}
    for stage, unique in candidates.items():
        by_operation = defaultdict(lambda: defaultdict(list))
        for row in unique.values():
            by_operation[_operation(row)][row["label"]].append(row)
        available[stage] = {op:pair for op,pair in by_operation.items() if all(pair[label] for label in LABELS)}
    return available


def _assign_groups(available, groups, quotas):
    # Keep all holdout-eligible operation components in validation/test.
    # Among them, choose a balanced allocation of pair capacity in both apps.
    capacity = defaultdict(Counter)
    for (app,op), by_label in available["holdout"].items():
        capacity[groups[(app,op)]][app] += min(len(by_label[label]) for label in LABELS)
    total = sum(capacity.values(), Counter())
    need = quotas["validation"] + quotas["test"]
    if any(total[app] < need for app in APPLICATIONS):
        raise ValueError(f"Insufficient holdout pairs by application: {dict(total)}")
    ordered = sorted(capacity, key=lambda g:(-sum(capacity[g][a]/total[a] for a in APPLICATIONS), _rank(g)))
    partitions = {group:"train" for group in groups.values()}
    # Check feasibility with the remaining capacity while balancing both apps.
    # Backtrack only if assigning a whole component blocks a later quota.
    def allocate(index, validation, remaining):
        if any(validation[a]+remaining[a] < quotas["validation"] or
               total[a]-validation[a] < quotas["test"] for a in APPLICATIONS):
            return False
        if index == len(ordered):
            return True
        group = ordered[index]
        mass = capacity[group]
        rest = remaining - mass
        assigned = total - rest
        choices = {"validation":validation+mass, "test":validation}
        def distance(part):
            return sum(((choices[part][a]-assigned[a]*quotas["validation"]/need)/total[a])**2
                       for a in APPLICATIONS)
        for part in sorted(choices, key=lambda p:(distance(p), _rank(group+p))):
            if allocate(index+1, choices[part], rest):
                partitions[group] = part
                return True
        return False
    if not allocate(0, Counter(), total):
        raise ValueError("No component-disjoint validation/test split can satisfy the per-app quotas")
    return partitions


def _matched_pairs(by_label):
    by_campaign = defaultdict(list)
    for row in by_label["sqli"]:
        by_campaign[row["campaign"]].append(row)
    # Prefer reservoir events within each campaign. Alternate campaigns rather
    # than taking many copies of one campaign to fill an operation's quota.
    attacks = round_robin([by_campaign[c] for c in sorted(by_campaign,key=_rank)])
    return zip(by_label["legit"], attacks)


def select_grouped(ledger, *, old_train_ids, quotas=None, excluded_fingerprints=()):
    """Return id -> role, id -> component, and a JSON-compatible aggregate audit.

    The caller pins the parent release of the input ledger. Quotas are pairs per
    application. An operation contributes equally many benign and SQLi events.
    """
    quotas = dict(DEFAULT_PAIRS_PER_APP if quotas is None else quotas)
    if set(quotas) != set(PARTS) or any(type(n) is not int or n < 1 for n in quotas.values()):
        raise ValueError("Expected positive pair quotas for train, validation and test")
    rows = [r for r in ledger if r["source"] == "superviz26" and r["application"] in APPLICATIONS]
    if not rows or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Empty inventory or repeated Superviz26 IDs")
    labels = defaultdict(set)
    for r in rows:
        if (r["status"] != "logged_sql_control" or r["label"] not in LABELS or not r["id"] or
                not r["operation"] or (r["label"] == "sqli" and not r["campaign"]) or
                any(not r[p+k] for p in ("sql_", "template_") for k in HASHES)):
            raise ValueError("Incomplete logged Superviz26 event or operation fingerprint")
        labels[r["sql_sha"]].add(r["label"])
    conflicts = {digest for digest,values in labels.items() if len(values) > 1}
    previous = set(old_train_ids)
    groups = _components(rows)
    available = _candidate_pools(rows, previous, conflicts, set(excluded_fingerprints))
    partitions = _assign_groups(available, groups, quotas)
    assignments, selected_groups, summary = {}, {}, {}
    for part in PARTS:
        operations = available["train" if part=="train" else "holdout"]
        summary[part] = {}
        for app in APPLICATIONS:
            keys = sorted((op for op in operations if op[0] == app and partitions[groups[op]] == part),
                          key=lambda op:_rank(op[1]))
            pairs = round_robin([_matched_pairs(operations[op]) for op in keys])
            selected = []
            for i in range(quotas[part]):
                try:
                    selected.extend(next(pairs))
                except StopIteration:
                    raise ValueError(f"{app}/{part} has only {i} matched pairs") from None
            for r in selected:
                assignments[r["id"]] = part
                selected_groups[r["id"]] = groups[_operation(r)]
            summary[part][app] = {
                "labels":dict(Counter(r["label"] for r in selected)),
                "operations":len({_operation(r) for r in selected}),
                "components":len({selected_groups[r["id"]] for r in selected}),
                "campaigns":len({r["campaign"] for r in selected if r["campaign"]}),
                "previous_roles":{label:dict(Counter(r["previous_role"] for r in selected if r["label"]==label))
                                  for label in LABELS},
            }
    audit = dict(seed=SEED, grouping="all_candidate_operations_scoped_campaigns_sql_and_template_sha_lex_shape",
                 campaign_namespace="application", quotas_pairs_per_application=quotas, inventory_rows=len(rows),
                 inventory_components=len(set(groups.values())), conflicting_exact_sql=len(conflicts),
                 historical_train_rows=sum(r["previous_role"]=="train" for r in rows),
                 holdout_forbids_historical_train_operation_campaign_and_all_fingerprints=True,
                 by_role_application=summary)
    return assignments, selected_groups, audit
