"""Read the fixed 300-query Kimi few-shot archive without calling the API."""
from collections import Counter
from hashlib import sha256

from prepare_mysql_llm_validation import fingerprint
from report_mysql_llm_300 import verify_receipt
from report_mysql_llm_paired_validation import FEW, ZERO, check_manifests
from report_mysql_llm_prefix import COUNT, DEST
from report_mysql_llm_validation import OUT, SUBSET_DIR, align, read
from run_mysql_llm_kimi import MODEL
from run_mysql_llm_pilot import digest


def load_kimi_300():
    """Return original responses in the order of the frozen validation prefix."""
    subset = read(SUBSET_DIR / "validation_500.json")
    few = read(OUT / "manifest.json")
    check_manifests(subset, {FEW: few, ZERO: read(OUT / ZERO / "manifest.json")})
    rows = align(subset, few, read(OUT / "responses.json"), mode=FEW)[:COUNT]
    selection = read(DEST / "selection.json")
    keys = [row["sql_sha256"] for row in rows]
    if (selection["rows"] != COUNT or selection["sql_sha256"] != keys
            or selection["source_selection_sha256"] != digest(subset)
            or selection["subset_sql_sha256"] != fingerprint(keys)
            or selection["ordered_sql_sha256"] != sha256("\n".join(keys).encode()).hexdigest()
            or selection["groups"] != len({row["group_id"] for row in rows})
            or selection["classes"] != Counter(row["expected"] for row in rows)
            or any(selection[field] != subset[field] for field in ("release", "split", "parent_sql_sha256"))):
        raise ValueError("Kimi response population differs from the frozen 300-row validation selection")
    for row, member in zip(rows, few["records"][:COUNT], strict=True):
        verify_receipt(row, member, MODEL)
    return [
        {
            "sql_sha256": row["sql_sha256"],
            "group_id": row["group_id"],
            "expected": row["expected"],
            "label": row["label"] if row["status"] == "ok" else None,
            "elapsed_s": row["elapsed_s"],
            "total_tokens": (row.get("usage") or {}).get("total_tokens"),
        }
        for row in rows
    ]
