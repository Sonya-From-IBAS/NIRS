"""Keep the versioned diagnostic batch outside working MySQL partitions."""
import json
from pathlib import Path


MANIFEST = Path(__file__).resolve().parents[1] / "data/scenarios/mysql_diagnostic_batch_v1/contracts.json"
FIELDS = ("application", "operation", "family")


def load_reserved_contracts(path=None):
    path = Path(path) if path is not None else MANIFEST
    contracts = json.loads(path.read_bytes())["contracts"]
    if not isinstance(contracts, list) or not contracts:
        raise ValueError("Missing diagnostic batch contracts")
    if path.resolve() == MANIFEST:
        for family in ("O13", "O14"):
            candidate = json.loads(MANIFEST.with_name(f"{family.lower()}_candidate.json").read_bytes())
            if candidate["intended_role"] != "diagnostic" or candidate["family"] != family:
                raise ValueError(f"Invalid {family} diagnostic reservation")
            contracts.append(candidate)
        additional = json.loads(MANIFEST.with_name("r8_contracts.json").read_bytes())["contracts"]
        if len(additional) != 8 or any(r["intended_role"] != "diagnostic" for r in additional):
            raise ValueError("Invalid R8 diagnostic reservation")
        for field in FIELDS:
            values = [r[field].casefold() for r in (*contracts, *additional)]
            if len(set(values)) != len(values):
                raise ValueError("Duplicate diagnostic reservation: " + field)
        contracts.extend(additional)
    return contracts


def load_reserved_keys(path=None):
    keys = set()
    for contract in load_reserved_contracts(path):
        for field in FIELDS:
            value = contract[field]
            if not isinstance(value, str) or not value.strip() or value != value.strip():
                raise ValueError(f"Invalid diagnostic batch {field}")
            keys.add((field, value.casefold()))
    return keys


def require_working_contract(reserved, *sources):
    """Check each recorded identity independently, even when two sources disagree."""
    for source in sources:
        for field in FIELDS:
            value = source.get(field)
            if value is not None and (field, value.strip().casefold()) in reserved:
                raise ValueError(f"Working selection uses reserved diagnostic {field}: {value}")
