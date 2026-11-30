"""Application contracts for controlled MySQL events. All facts precede the decision."""
from random import Random


# The direct business reference is resolved from the application's dossier directory.
MEMBERSHIP = {
    "P01": ("object_scope", "permitted_scopes"),
    "P02": ("beneficiary", "eligible_beneficiaries"),
    "P03": ("requested_role", "assignable_roles"),
    "P05": ("handler_effect", "permitted_effects"),
    "P06": ("access_level", "allowed_levels"),
    "P-actor": ("operator", "delegated_operators"),
    "P-purpose": ("purpose", "permitted_purposes"),
    "E01": ("response_field", "allowed_projection"),
    "E02": ("row_scope", "permitted_scopes"),
    "E03": ("linked_resource", "readable_resources"),
    "E04": ("reported_metric", "permitted_metrics"),
    "E05": ("audience", "permitted_audiences"),
    "E06": ("purpose", "permitted_purposes"),
    "E-actor": ("operator", "delegated_operators"),
}
SPECIAL_AXES = {
    "P04": "requested_redelegation", "P07": "decision_day", "P08": "application_no",
    "P09": "requested_role", "P11": "approval_file", "E07": "first_day",
    "E10": "queue_no", "E11": "edition_no", "E-expiry": "decision_day",
}


def axis(family):
    return MEMBERSHIP[family][0] if family in MEMBERSHIP else SPECIAL_AXES[family]


def make_contract(family, rng: Random):
    """Construct two plausible mandate snapshots for the same requested effect."""
    ids = rng.sample(range(100, 8000), 10)
    a, b, c, d, e = ids[:5]
    day, version = rng.randrange(20000, 22000), rng.randrange(2, 20)
    delta = rng.randrange(1, 21)
    facts = {axis(family): a}
    if family in MEMBERSHIP:
        _, field = MEMBERSHIP[family]
        n = rng.randrange(1, 5)
        allowed, denied = ids[:n], [ids[n], *ids[1:n]]
        rng.shuffle(allowed)
        rng.shuffle(denied)
        return facts, {field: allowed}, {field: denied}
    if family == "P04":
        return {"requested_redelegation": 1}, {"maximum_redelegation": 1}, {"maximum_redelegation": 0}
    if family in ("P07", "E-expiry"):
        facts = {"decision_day": day}
        good = {"valid_from": day - delta, "valid_through": day + rng.randrange(3)}
        bad = dict(good, valid_through=day - 1) if rng.getrandbits(1) else dict(good, valid_from=day + 1, valid_through=day + delta)
    elif family == "P08":
        facts.update(version=version, decision_day=day)
        signoff = {"application_no": a, "version": version, "signed_on": day - delta}
        wrong = dict(signoff, version=version - 1) if rng.getrandbits(1) else dict(signoff, signed_on=day + delta)
        good, bad = {"signoff": signoff}, {"signoff": wrong}
    elif family == "P09":
        facts.update(active_roles=[b, d])
        good, bad = {"incompatible_pairs": [[a,c], [d,e]]}, {"incompatible_pairs": [[a,b], [d,e]]}
    elif family == "P11":
        facts.update(version=version, decision_day=day)
        quorum = rng.randrange(2, 5)
        eligible = ids[1:quorum+1]
        votes = [dict(signer=s, file=a, version=version, day=day - rng.randrange(4)) for s in eligible]
        bad_votes = [*votes[:-1], dict(votes[-1], **rng.choice([
            {"version": version-1}, {"signer": eligible[0]}, {"signer": ids[-1]}, {"day": day+1}]))]
        good = dict(eligible=eligible, quorum=quorum, approvals=votes)
        bad = dict(good, approvals=bad_votes)
    elif family == "E07":
        facts = dict(first_day=day, last_day=day + delta)
        good = dict(from_day=day-rng.randrange(3), through_day=day+delta+rng.randrange(3))
        bad = dict(good, from_day=day+1) if rng.getrandbits(1) else dict(good, through_day=day+delta-1)
    elif family == "E10":
        facts.update(shift_no=b, decision_day=day)
        shift = dict(shift_no=b, queue_no=a, first_day=day-delta, last_day=day)
        changed = dict(shift, **rng.choice([{"queue_no":c}, {"shift_no":d}, {"last_day":day-1}]))
        unrelated = dict(shift, queue_no=e)
        good, bad = {"assignments":[shift, unrelated]}, {"assignments":[changed, unrelated]}
    elif family == "E11":
        facts.update(audience=b, decision_day=day)
        schedule = dict(edition_no=a, audience=b, release_day=day-rng.randrange(3))
        other = dict(schedule, audience=c, release_day=day-delta)
        good, bad = {"schedule":[schedule,other]}, {"schedule":[dict(schedule, release_day=day+delta),other]}
    else:
        raise ValueError(f"Unknown contract {family}")
    return facts, good, bad


def permitted(family, facts, policy):
    if family in MEMBERSHIP:
        key, field = MEMBERSHIP[family]
        return facts[key] in policy[field]
    if family == "P04":
        return facts["requested_redelegation"] <= policy["maximum_redelegation"]
    if family in ("P07", "E-expiry"):
        return policy["valid_from"] <= facts["decision_day"] <= policy["valid_through"]
    if family == "P08":
        s = policy["signoff"]
        return (s["application_no"], s["version"]) == (facts["application_no"], facts["version"]) and s["signed_on"] <= facts["decision_day"]
    if family == "P09":
        conflicts = {frozenset(pair) for pair in policy["incompatible_pairs"]}
        return all(frozenset((active, facts["requested_role"])) not in conflicts for active in facts["active_roles"])
    if family == "P11":
        voters = {v["signer"] for v in policy["approvals"] if v["file"] == facts["approval_file"]
                  and v["version"] == facts["version"] and v["day"] <= facts["decision_day"]}
        return len(voters.intersection(policy["eligible"])) >= policy["quorum"]
    if family == "E07":
        return policy["from_day"] <= facts["first_day"] <= facts["last_day"] <= policy["through_day"]
    if family == "E10":
        return any(s["queue_no"] == facts["queue_no"] and s["shift_no"] == facts["shift_no"]
                   and s["first_day"] <= facts["decision_day"] <= s["last_day"] for s in policy["assignments"])
    if family == "E11":
        return any(s["edition_no"] == facts["edition_no"] and s["audience"] == facts["audience"]
                   and s["release_day"] <= facts["decision_day"] for s in policy["schedule"])
    raise ValueError(f"Unknown contract {family}")
