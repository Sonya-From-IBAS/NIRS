"""Reconcile the original four-domain stratified scan with the historical operation registry.

Requires the four .local/superviz26/<domain>.json pilot snapshots, zip-tail.bin and
results/superviz26_pilot/data_audit.json. Reads local files only. Run with --save
to freeze the aggregate report; SQL texts and individual event IDs are not exported.
"""
import argparse
import json
import zipfile
from collections import Counter

from mysql_diagnostic_public_inventory import LEDGER, V3, V3_AUDIT, _read_ids, _screen_superviz
from mysql_superviz_registry import install_snapshot
from storage import ROOT, file_hash
from superviz_fresh_controls import TAIL_SHA256
from train_mysql_grouped import as_json


LOCAL = ROOT / ".local/superviz26"
SCAN = ROOT / "results/superviz26_pilot/data_audit.json"
OUTPUT = ROOT / "results/mysql_diagnostic_batch_plan_v1/superviz_operation_coverage.json"


def domain_coverage(app, snapshot, scan, member, registered):
    audit = snapshot["audit"]
    if any(scan.get(key) != value for key, value in audit.items()):
        raise ValueError(f"{app}: local scan totals disagree with original audit")
    if (audit["CRC32"] != f"{member.CRC:08x}" or audit["member"] != member.filename
            or audit["member_bytes"] != member.file_size or not audit["integrity"].startswith("ZipFile reached member EOF")
            or sum(audit["source_labels"].values()) != audit["counts"]["raw"]):
        raise ValueError(f"{app}: original scan details disagree with pinned ZIP directory or totals")
    samples = snapshot["samples"]
    if len(samples) != audit["sample_rows"] or len({row["row"] for row in samples}) != len(samples):
        raise ValueError(f"{app}: incomplete or repeated sample rows")
    strata = Counter()
    by_label = {0:set(), 1:set()}
    for row in samples:
        if (row["domain"] != app or not row["template"] or row["label"] not in by_label
                or not 0 <= row["row"] < audit["counts"]["raw"]):
            raise ValueError(f"{app}: invalid domain, operation, label or source row number")
        key = (row["label"], row["template"], row["technique"])
        strata[key] += 1
        by_label[row["label"]].add(f"{app}:{row['template']}")
    operations = by_label[0] | by_label[1]
    if len(strata) != audit["strata"] or max(strata.values()) > 50 or len(operations) != audit["templates"]:
        raise ValueError(f"{app}: incomplete coverage of the original strata or templates")
    return dict(source_rows=audit["counts"]["raw"], retained_strata=len(strata), source_operations=len(operations),
                legit_operations=len(by_label[0]), sqli_operations=len(by_label[1]),
                registered_operations=len(operations & registered),
                unregistered_operations=len(operations - registered),
                unregistered_legit_operations=len(by_label[0] - registered),
                unregistered_sqli_operations=len(by_label[1] - registered))


def audit_operations():
    tail = LOCAL / "zip-tail.bin"
    if file_hash(tail) != TAIL_SHA256:
        raise ValueError("Unrecognised Superviz26 archive directory")
    old_scan = json.loads(SCAN.read_bytes())["source_domains"]
    membership = json.loads((ROOT / V3_AUDIT).read_bytes())
    inputs = {path:file_hash(ROOT / path) for path in (LEDGER, V3)}
    if (inputs[LEDGER] != membership["historical_registry_sha256"]
            or inputs[V3] != membership["public_membership_artifact"]):
        raise ValueError("Different historical or working membership from the frozen grouped release")
    old = _read_ids(ROOT / LEDGER, lambda row: row["source"] == "superviz26")
    study = _read_ids(ROOT / V3, lambda row: row["source"] == "superviz26")
    screen = _screen_superviz(old, study)
    if set(screen["applications"]) != set(old_scan):
        raise ValueError("Domains differ between registry and original scan")
    registry = {(r["application"], r["operation"]) for r in (old | study).values()}
    inputs[str(SCAN.relative_to(ROOT).as_posix())] = file_hash(SCAN)
    inputs[str(tail.relative_to(ROOT).as_posix())] = TAIL_SHA256
    by_domain = {}
    with zipfile.ZipFile(tail) as directory:
        all_originals = {m.filename for m in directory.infolist()
                         if m.filename.startswith("superviz26-full/") and m.filename.endswith(".csv")}
        if all_originals != {f"superviz26-full/{app}.csv" for app in old_scan}:
            raise ValueError("Original source CSV set differs from four audited domains")
        for app in sorted(old_scan):
            cache = LOCAL / f"{app}.json"
            inputs[cache.relative_to(ROOT).as_posix()] = file_hash(cache)
            member = directory.getinfo(f"superviz26-full/{app}.csv")
            operations = {op for domain, op in registry if domain == app}
            by_domain[app] = domain_coverage(app, json.loads(cache.read_bytes()), old_scan[app], member, operations)
    totals = {key:sum(domain[key] for domain in by_domain.values()) for key in next(iter(by_domain.values()))}
    return dict(source_doi="10.5281/zenodo.21068333", input_sha256=inputs, by_domain=by_domain, totals=totals,
                registered_by_class=screen["registered_by_class"], registered_components=screen["connected_operation_groups"],
                registered_components_without_exposure=screen["groups_without_v3_or_historical_exposure"],
                scope="All original domains. The historical scan kept at least one row per eligible "
                      "(label, query_template_id, technique) stratum. Eligible rows have label 0 or 1, nonempty SQL, "
                      "and exclude insider technique and admin statements. Operations are domain-scoped template IDs.",
                interpretation="A previously recorded operation shares the project's operation grouping. "
                               "Coverage of operations does not establish that each source event was seen. "
                               "This recount uses scan metadata and does not compare all source SQL bodies.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", action="store_true", help="write or verify the pinned aggregate snapshot")
    args = parser.parse_args()
    report = audit_operations()
    if args.save:
        OUTPUT.parent.mkdir(parents=True, exist_ok=True)
        install_snapshot(OUTPUT, as_json(report))
    print(json.dumps(report["totals"], sort_keys=True))
