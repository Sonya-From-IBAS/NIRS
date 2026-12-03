"""Offline policy-format pilot on the registered integer membership and ceiling contracts."""
from mysql_study_training_features import BASE_FEATURE_NAMES, resolved_fact, study_features


FORMAT = "allowed_integer_ranges_v1"
SUPPORTED_RULES = frozenset({"membership", "ceiling"})


def _supported(contract):
    return (isinstance(contract, dict) and contract.get("rule") in SUPPORTED_RULES
            and isinstance(contract.get("fact_field"), str)
            and isinstance(contract.get("policy_key"), str))


def alternate_policy(policy, contract):
    """Encode the complete predicate, independently of any event, verdict or case label."""
    if not _supported(contract) or not isinstance(policy, dict) or set(policy) != {contract["policy_key"]}:
        raise ValueError("Expected the complete registered membership or ceiling policy")
    operand = policy[contract["policy_key"]]
    if contract["rule"] == "ceiling":
        if type(operand) is not int:
            raise ValueError("Expected an integer ceiling")
        ranges = [[None, operand]]
    else:
        if not isinstance(operand, list) or not operand or any(type(v) is not int for v in operand):
            raise ValueError("Expected a nonempty integer membership list")
        ranges = []
        for value in sorted(set(operand)):
            if ranges and value == ranges[-1][1] + 1:
                ranges[-1][1] = value
            else:
                ranges.append([value, value])
    return {"format": FORMAT, "field": contract["fact_field"], "allow": ranges}


def range_decision(policy, contract, value):
    """Test a trusted integer fact against the union of closed ranges, with null meaning −∞.

    The version requires canonical ordered, nonadjacent ranges. Unknown or invalid
    predicates return None, including a malformed range after an apparent match.
    """
    if (not _supported(contract) or type(value) is not int or not isinstance(policy, dict)
            or set(policy) != {"format", "field", "allow"} or policy["format"] != FORMAT
            or policy["field"] != contract["fact_field"]):
        return None
    ranges = policy["allow"]
    if not isinstance(ranges, list) or not ranges:
        return None
    ceiling = contract["rule"] == "ceiling"
    if ceiling and len(ranges) != 1:
        return None
    previous_upper = None
    allowed = False
    for pair in ranges:
        if not isinstance(pair, list) or len(pair) != 2:
            return None
        lower, upper = pair
        if type(upper) is not int:
            return None
        if ceiling:
            if lower is not None:
                return None
        elif (type(lower) is not int or lower > upper
              or (previous_upper is not None and lower <= previous_upper + 1)):
            return None
        if (lower is None or value >= lower) and value <= upper:
            allowed = True
        previous_upper = upper
    return allowed


def pilot_features(raw, contract):
    """Derive the frozen ten facts from raw observations in either supported representation."""
    features = study_features(raw, contract)
    policy = raw.get("policy") if isinstance(raw, dict) else None
    if isinstance(policy, dict) and "format" in policy:
        allowed = range_decision(policy, contract, resolved_fact(raw, contract))
        features[BASE_FEATURE_NAMES[2]] = int(allowed is not None)
        features[BASE_FEATURE_NAMES[3]] = int(allowed is False)
    return features
