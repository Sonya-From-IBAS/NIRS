"""Keep the versioned diagnostic batch outside working MySQL partitions."""
import json
from pathlib import Path


MANIFEST = Path(__file__).resolve().parents[1] / "data/scenarios/mysql_diagnostic_batch_v1/contracts.json"
FIELDS = ("application", "operation", "family")


def load_reserved_keys(path=None):
    contracts = json.loads((path or MANIFEST).read_bytes())["contracts"]
    if not isinstance(contracts, list) or not contracts:
        raise ValueError("Missing diagnostic batch contracts")
    keys = set()
    for contract in contracts:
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
