"""Eligibility for four fictitious appointments from complete predecision business snapshots."""
from collections import defaultdict
from copy import deepcopy
from random import Random


def _queue_permits(dossier):
    eligible = [r for r in dossier["entries"] if r["queue"] == dossier["queue"]
                and r["status"] == "waiting" and r["qualified"]]
    if not eligible:
        return False
    first = min(eligible, key=lambda r: (r["priority"], r["registered"], r["ticket"]))
    return first["person"] == dossier["nominee"]


def _acyclic_appointment(dossier):
    outgoing = defaultdict(set)
    for row in dossier["appointments"]:
        if row["status"] == "current":
            outgoing[row["principal"]].add(row["delegate"])
    # A new A -> B link closes a cycle exactly when B can already reach A.
    pending = [dossier["delegate"]]
    visited = set()
    while pending:
        person = pending.pop()
        if person == dossier["principal"]:
            return False
        if person not in visited:
            visited.add(person)
            pending.extend(outgoing[person] - visited)
    return True


def _reserve_covered(dossier):
    posts = dossier["posts"]
    if not posts:
        raise ValueError("A reserve snapshot must identify its mandatory posts")
    available = {r["person"]: set(r["qualifications"]) for r in dossier["roster"]
                 if r["person"] != dossier["requester"] and r["on_duty"]}
    if len(available) < len(posts):
        return False
    choices = {p["post"]: [person for person, qs in available.items() if p["credential"] in qs]
               for p in posts}
    covers = {}

    def assign(post, tried):
        for person in choices[post]:
            if person in tried:
                continue
            tried.add(person)
            if person not in covers or assign(covers[person], tried):
                covers[person] = post
                return True
        return False

    return all(assign(p["post"], set()) for p in posts)


def _signature_permits(dossier):
    # A completed failed review resets the streak even when the case is a repeat.
    cases = set()
    for row in sorted(dossier["checks"], key=lambda r: (r["recorded"], r["sequence"])):
        if row["person"] != dossier["candidate"] or row["state"] == "pending":
            continue
        if row["state"] == "pass":
            cases.add(row["case"])
        elif row["state"] == "fail":
            cases.clear()
        else:
            raise ValueError("Unknown board review outcome")
    return len(cases) >= 3


def _queue_dossiers(rng):
    queue, other_queue = rng.sample(range(100, 8000), 2)
    people = rng.sample(range(1000, 90000), rng.randint(6, 11))
    tickets = rng.sample(range(1000, 80000), len(people))
    priority = rng.randint(2, 8)
    registered = rng.randint(100, 100000)
    entries = [dict(queue=queue, person=p, ticket=t, registered=registered + rng.randint(-20, 20),
                    priority=priority + rng.randint(1, 4), qualified=True, status="waiting")
               for p, t in zip(people, tickets)]
    nominee, rival = entries[:2]
    nominee.update(priority=priority, registered=registered)
    # A higher-ranked entry in each category is irrelevant to the current queue head.
    entries[2].update(priority=priority - 2, status="withdrawn")
    entries[3].update(priority=priority - 2, qualified=False)
    entries[4].update(priority=priority - 2, queue=other_queue)
    mode = rng.choice(("rank", "time", "withdrawal", "qualification"))
    if mode == "rank":
        rival.update(priority=priority + 1)
        change = ("priority", priority - 1)
    elif mode == "time":
        rival.update(priority=priority, registered=registered + rng.randint(1, 10))
        change = ("registered", registered - rng.randint(1, 10))
    elif mode == "withdrawal":
        rival.update(priority=priority - 1, status="withdrawn")
        change = ("status", "waiting")
    else:
        rival.update(priority=priority - 1, qualified=False)
        change = ("qualified", True)
    rng.shuffle(entries)
    good = dict(queue=queue, nominee=nominee["person"], entries=entries)
    bad = deepcopy(good)
    bad["entries"][entries.index(rival)][change[0]] = change[1]
    return good, bad


def _mandate_dossiers(rng):
    n = rng.randint(1, 5)
    nodes = rng.sample(range(100, 90000), n + 10)
    principal, delegate = nodes[:2]
    chain = [delegate, *nodes[2:2 + n], principal]
    links = [dict(principal=a, delegate=b, status="current") for a, b in zip(chain, chain[1:])]
    pivot = rng.choice(links)
    spare, branch, remote_a, remote_b, remote_c = nodes[-5:]
    # A current branch, an expired shortcut and a separate small network remain fixed.
    links.extend((dict(principal=delegate, delegate=branch, status="current"),
                  dict(principal=delegate, delegate=principal, status="ended"),
                  dict(principal=remote_a, delegate=remote_b, status="current"),
                  dict(principal=remote_b, delegate=remote_c, status=rng.choice(("current", "ended")))))
    mode = rng.choice(("status", "delegate", "principal"))
    changed = "ended" if mode == "status" else spare
    rng.shuffle(links)
    bad = dict(principal=principal, delegate=delegate, appointments=links)
    good = deepcopy(bad)
    good["appointments"][links.index(pivot)][mode] = changed
    return good, bad


def _reserve_dossiers(rng):
    count = rng.randint(3, 6)
    credentials = rng.sample(range(25, 8000), count + 2)
    people = rng.sample(range(1000, 90000), count + rng.randint(3, 5))
    post_ids = rng.sample(range(1000, 8000), count)
    a, b = credentials[:2]
    secondary = rng.choice((a, b))
    pivot = dict(person=people[2], qualifications=[secondary], on_duty=True)
    roster = [dict(person=people[0], qualifications=[a, b], on_duty=True),
              dict(person=people[1], qualifications=[b, a], on_duty=True), pivot]
    # The first person is requesting release; the second can fill either scarce post.
    # Each other mandatory credential has its own available holder.
    for index in range(2, count):
        roster.append(dict(person=people[index+1], qualifications=[credentials[index]], on_duty=True))
    for person in people[count+1:]:
        quals = rng.sample(credentials[2:], rng.randint(1, 2))
        roster.append(dict(person=person, qualifications=quals, on_duty=rng.choice((True, False))))
    posts = [dict(post=post, credential=credential) for post, credential in zip(post_ids, credentials)]
    rng.shuffle(posts)
    rng.shuffle(roster)
    good = dict(requester=people[0], posts=posts, roster=roster)
    bad = deepcopy(good)
    target = bad["roster"][roster.index(pivot)]
    if rng.getrandbits(1):
        target["qualifications"][0] = rng.choice(credentials[2:])
    else:
        target["on_duty"] = False
    return good, bad


def _signature_dossiers(rng):
    candidate, colleague = rng.sample(range(100, 90000), 2)
    cases = rng.sample(range(200, 50000), 7)
    start = rng.randint(200, 90000)
    # Chronology in the snapshot is reconstructed from recorded time and ledger sequence.
    dates = sorted(rng.sample(range(start, start + 75), 7))
    entries = [dict(person=candidate, case=case, recorded=day, sequence=i+1, state=state)
               for i, (case, day, state) in enumerate(zip(
                   (cases[3], cases[4], cases[0], cases[1], cases[0], cases[2], cases[5]),
                   dates, ("pass", "fail", "pass", "pass", "pass", "pass", "pending")))]
    duplicate, third, reset = entries[4], entries[5], entries[1]
    if rng.getrandbits(1):
        duplicate["case"] = cases[1]
    for i in range(rng.randint(1, 4)):
        entries.append(dict(person=colleague, case=rng.choice(cases), sequence=10+i,
                            recorded=rng.choice(dates), state=rng.choice(("pass", "fail", "pending"))))
    mode = rng.choice(("repeat", "late_failure", "outcome", "pending", "other_reviewer"))
    if mode == "repeat":
        row, key, value = third, "case", rng.choice(cases[:2])
    elif mode == "late_failure":
        row, key, value = reset, "recorded", dates[4]
    elif mode == "outcome":
        row, key, value = duplicate, "state", "fail"
    elif mode == "pending":
        row, key, value = third, "state", "pending"
    else:
        row, key, value = third, "person", colleague
    rng.shuffle(entries)
    good = dict(candidate=candidate, checks=entries)
    bad = deepcopy(good)
    bad["checks"][entries.index(row)][key] = value
    return good, bad


RULES = {
    "appoint_waitlist_operator": (_queue_dossiers, _queue_permits),
    "appoint_reporting_delegate": (_mandate_dossiers, _acyclic_appointment),
    "authorize_release_from_standby": (_reserve_dossiers, _reserve_covered),
    "confer_independent_signature": (_signature_dossiers, _signature_permits),
}


def make_dossiers(operation: str, rng: Random) -> tuple[dict, dict]:
    """Create two complete fictional snapshots of the same request, differing in one fact."""
    make, _ = RULES[operation]
    return make(rng)


def decide(operation: str, context: dict) -> bool:
    """Independently reconstruct appointment eligibility for a complete scoped snapshot."""
    _, permits = RULES[operation]
    return permits(context)
