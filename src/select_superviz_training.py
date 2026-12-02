"""Reproducibly sample matched MySQL cases from the original Superviz26 training pools."""
from collections import defaultdict, deque
from hashlib import sha256


APPLICATIONS = ("OurAirports", "sakila")
LABELS = ("legit", "sqli")
QUOTA_PER_APP_LABEL = 350
SEED = "nirs-superviz26-operation-matched-v1"


def stable_order(value):
    digest = sha256((SEED + "\0" + value).encode("utf-8")).digest()
    return digest, value


def round_robin(queues):
    pending = deque(iter(items) for items in queues)
    while pending:
        items = pending.popleft()
        try:
            item = next(items)
        except StopIteration:
            continue
        yield item
        pending.append(items)


def select_training(ledger, *, quota=QUOTA_PER_APP_LABEL):
    """Return original record IDs. The caller verifies the pinned source version."""
    if type(quota) is not int or quota <= 0:
        raise ValueError("The per-application, per-label quota must be a positive integer")
    eligible = (r for r in ledger if r["source"] == "superviz26" and r["previous_role"] == "train"
                and r["application"] in APPLICATIONS and r["status"] == "logged_sql_control")
    by_query = {}
    seen_ids = set()
    for row in sorted(eligible, key=lambda r: stable_order(r["id"])):
        if not row["id"] or row["id"] in seen_ids:
            raise ValueError("Missing or repeated Superviz26 training ID")
        seen_ids.add(row["id"])
        if not row["sql_sha"] or not row["operation"] or row["label"] not in LABELS:
            raise ValueError("Incomplete SQL fingerprint, operation or source label")
        if row["label"] == "sqli" and not row["campaign"]:
            raise ValueError("Missing attack campaign in the Superviz26 training pool")
        other = by_query.setdefault(row["sql_sha"], row)
        if other["label"] != row["label"]:
            raise ValueError("Conflicting labels on identical SQL in the training pool")

    pools = defaultdict(list)
    for row in by_query.values():
        pools[row["application"], row["operation"], row["label"]].append(row)

    selected = set()
    for app in APPLICATIONS:
        operations = sorted({op for domain, op, _ in pools if domain == app}, key=stable_order)
        operation_pairs = []
        for operation in operations:
            controls = pools[app, operation, "legit"]
            attacks = pools[app, operation, "sqli"]
            if not controls or not attacks:
                continue
            campaigns = defaultdict(list)
            for attack in attacks:
                campaigns[attack["campaign"]].append(attack)
            attack_order = round_robin([campaigns[k] for k in sorted(campaigns, key=stable_order)])
            operation_pairs.append(zip(controls, attack_order))
        pairs = round_robin(operation_pairs)
        for count in range(quota):
            try:
                control, attack = next(pairs)
            except StopIteration:
                raise ValueError(f"{app} has only {count} matched pairs for quota {quota}") from None
            selected.update((control["id"], attack["id"]))
    return selected
