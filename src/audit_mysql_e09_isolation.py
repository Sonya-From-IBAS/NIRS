"""Verify isolation of the reserved consent contract, including the first diagnostic release."""
import json

from audit_mysql_p10_isolation import audit_isolation as audit_registered_history
from storage import ROOT, Storage, file_hash


VERSION = "mysql-diagnostic-e09-v1"
PREVIOUS = "mysql-diagnostic-p10-v1"
P10_ADMISSION = ROOT / "results/mysql_diagnostic_p10_v1/admission.json"


def _check_p10(report, prior, observed):
    rows = [r for r in report["mysql"]["by_release_and_role"] if r["release"] == PREVIOUS]
    if (PREVIOUS not in report["release_ids"] or len(rows) != 1 or rows[0]["role"] != "diagnostic"
            or rows[0]["rows"] != 12 or rows[0]["unverified_normalization"]):
        raise ValueError("Incomplete comparison to the P10 diagnostic group")
    expected = prior["spec"]
    if (prior["status"] != "admitted" or expected["release"] != PREVIOUS or not observed
            or observed["purpose"] != "independent_mysql_diagnostic" or observed["rows"] != 12
            or observed["registered_seal"] != expected["membership_sha256"]
            or observed["actual_seal"] != expected["membership_sha256"]):
        raise ValueError("P10 database membership differs from the original admission")
    return dict(release=PREVIOUS, rows=observed["rows"], membership_sha256=observed["actual_seal"],
                admission_sha256=file_hash(P10_ADMISSION))


def audit_isolation(events, store=None):
    store = store or Storage()
    scope = {(r["reference"]["family"],r["input"]["application"],r["input"]["operation"]) for r in events}
    if scope != {("E09","consent_archive","release_consented_extract")}:
        raise ValueError("Expected the reserved E09 application contract")
    report = audit_registered_history(events, store, excluded_release=VERSION)
    with store.connect() as conn:
        conn.execute("SET TRANSACTION READ ONLY")
        observed = conn.execute("""SELECT v.specification->>'purpose' AS purpose,
            v.specification->>'membership_sha256' AS registered_seal,count(*) AS rows,
            encode(sha256(convert_to(string_agg(r.record_id || chr(9) || (r.metadata->>'component')
                || chr(9) || (r.metadata->>'primary_class'), chr(10) ORDER BY r.record_id COLLATE "C"),'UTF8')),
                'hex') AS actual_seal FROM nirs.mysql_releases v JOIN nirs.mysql_records r USING(release_id)
            WHERE v.release_id=%s AND r.data_role='diagnostic' GROUP BY 1,2""", (PREVIOUS,)).fetchone()
    report["prior_diagnostic"] = _check_p10(report, json.loads(P10_ADMISSION.read_bytes()), observed)
    report["rule_scope"] = (
        "Training rules E05, E06 and E-expiry already involve recipient, purpose or validity time. "
        "E09 uses a subject-specific history of consent for a recipient and purpose at decision time. "
        "P10 uses simultaneous entitlement capacity. The claimed separation is at application and contract level."
    )
    return report
