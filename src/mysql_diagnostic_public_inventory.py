"""Screen public metadata for the independent MySQL diagnostic, without reading query bodies."""
import csv
import gzip
import json
from collections import Counter

from storage import ROOT, file_hash
from superviz_grouped_sampling import HASHES, _components


CLASSES = ("legit", "sqli")
USED_HISTORICAL = {"train", "calibration", "opened_development", "opened_regression"}
LEDGER = "results/mysql_admission/members.csv.gz"
V3 = "results/mysql_grouped_split/superviz_members.csv.gz"
V3_AUDIT = "results/mysql_grouped_split/audit.json"
SHORTLIST = "results/mysql_admission/independent/candidate_ids.csv"
QUEUE = "results/multiclass_stage2/review_queue.csv"
PREAUDIT = "results/multiclass_stage2/summary.json"
PINS = "results/multiclass_stage2/checksums.json"
SAME_EVENT_FIELDS = ("label", "application", "operation", "campaign", "previous_role",
                     *(prefix + key for key in HASHES for prefix in ("sql_", "template_")))


def _read_ids(path, select):
    with (gzip.open if path.suffix == ".gz" else open)(path, "rt", encoding="utf-8-sig", newline="") as stream:
        rows = [r for r in csv.DictReader(stream) if select(r)]
    distinct = {r["id"]:r for r in rows}
    if len(distinct) != len(rows):
        raise ValueError(f"Duplicate event ID in {path.name}")
    return distinct


def _class_counts(rows):
    counts = Counter(r["label"] for r in rows)
    if set(counts) - set(CLASSES):
        raise ValueError("Unexpected public reference class")
    return {k: counts[k] for k in CLASSES}


def _screen_superviz(old, selected):
    for rid in old.keys() & selected.keys():
        if any(old[rid][k] != selected[rid][k] for k in SAME_EVENT_FIELDS):
            raise ValueError("Different metadata for a shared event ID")
    if any(r["previous_role"] not in USED_HISTORICAL | {"unused_reservoir"}
           or r["evaluated_in_db"] not in {"0", "1"} for r in old.values()):
        raise ValueError("Unrecognised historical exposure")
    union = old | selected
    for row in union.values():
        if not (row["operation"] and row["application"] and all(row[p+k] for p in ("sql_", "template_") for k in HASHES)):
            raise ValueError("Incomplete operation or fingerprint")
    groups = _components(union.values())
    def group(row):
        return groups[row["application"], row["operation"]]
    all_groups = set(groups.values())
    selected_groups = {group(r) for r in selected.values()}
    history_groups = {group(r) for r in old.values() if r["previous_role"] in USED_HISTORICAL or r["evaluated_in_db"] == "1"}
    clear = [r for r in union.values() if group(r) not in selected_groups | history_groups]
    return dict(registered_by_class=_class_counts(union.values()), historical_by_class=_class_counts(old.values()),
                added_in_v3_by_class=_class_counts(r for k,r in selected.items() if k not in old),
                v3_by_role={role:_class_counts(r for r in selected.values() if r["role"] == role)
                            for role in sorted({r["role"] for r in selected.values()})},
                applications=sorted({r["application"] for r in union.values()}),
                connected_operation_groups=len(all_groups),
                groups_without_v3_member=len(all_groups - selected_groups),
                events_outside_v3_groups_by_class=_class_counts(r for r in union.values() if group(r) not in selected_groups),
                groups_without_v3_or_historical_exposure=len(all_groups - selected_groups - history_groups),
                remaining_after_historical_group_screen_by_class=_class_counts(clear),
                historical_role_counts=dict(Counter(r["previous_role"] for r in old.values())),
                historical_exposure_definition=sorted(USED_HISTORICAL) + ["evaluated_in_db"],
                historical_field_presence={key:sum(r["has_" + key] == "1" for r in old.values())
                                           for key in ("sql", "template", "operation", "type_hint", "supplied_params",
                                                       "request", "policy")},
                historical_parameter_origin=dict(Counter(r["parameter_origin"] for r in old.values())),
                screen_scope="Local registered events. Components link operations, application-scoped campaigns and "
                             "shared exact, lexical or masked hashes across SQL and templates. "
                             "Group exposure does not mean every member was used for fitting.")


def public_inventory():
    v3 = json.loads((ROOT / V3_AUDIT).read_bytes())
    pinned = json.loads((ROOT / PINS).read_bytes())
    digests = {key:file_hash(ROOT / key) for key in (LEDGER, V3, V3_AUDIT, SHORTLIST, QUEUE, PREAUDIT, PINS)}
    checks = {LEDGER:v3["historical_registry_sha256"], V3:v3["public_membership_artifact"],
              SHORTLIST:v3["reservations"]["evidence_sha256"]["candidate_ids.csv"],
              QUEUE:pinned["review_queue.csv"], PREAUDIT:pinned["summary.json"]}
    if any(digests[name] != expected for name,expected in checks.items()):
        raise ValueError("A published inventory differs from its manifest")
    old = _read_ids(ROOT / LEDGER, lambda r:r["source"] == "superviz26")
    selected = _read_ids(ROOT / V3, lambda r:r["source"] == "superviz26")
    result = _screen_superviz(old, selected)
    result["v3_binding_completeness_by_class"] = v3["bindings"]["by_label"]["superviz26"]
    result["dialect"] = v3["dialect"]
    shortlist = _read_ids(ROOT / SHORTLIST, lambda r:True)
    queue = _read_ids(ROOT / QUEUE, lambda r:r["corpus"] == "sqlstateguard")
    if shortlist.keys() != queue.keys() or any(
        (r["label"], r["source"], r["component"], r["sql_sha"], r["version"])
        != (queue[k]["primary_class"], queue[k]["source"], queue[k]["component"], queue[k]["sql_sha256"], queue[k]["version"])
        or r["status"] != "candidate_only" or r["reason"] != "dialect_and_context_unconfirmed"
        for k,r in shortlist.items()
    ):
        raise ValueError("Historical queue and reserved SQLStateGuard shortlist disagree")
    sources = old | selected
    known_hashes = {r[k] for r in sources.values() for k in ("sql_sha", "template_sha")}
    historical = json.loads((ROOT / PREAUDIT).read_bytes())["sqlstateguard_unknown_dialect_no_known_overlap"]
    historical_flags = ("fit_scope", "opened_or_development", "exact_fit_overlap", "component_fit_overlap",
                        "component_opened_overlap", "coarse_shape_fit_overlap")
    if any(any(row[k] != "0" for k in historical_flags) or row["dialect"] != "unknown"
           or row["predecision_context"] != "sql_only" for row in queue.values()):
        raise ValueError("A shortlisted record differs from the original history filter or source profile")
    guard = dict(shortlisted_by_class=_class_counts(shortlist.values()),
                 source_counts=dict(Counter(r["source"] for r in shortlist.values())),
                 component_count=len({r["component"] for r in shortlist.values()}),
                 historical_screen_unconfirmed_by_class=historical,
                 metadata={k:dict(Counter(r[k] for r in queue.values())) for k in
                           ("dialect", "predecision_context", "basis", "unit")},
                 direct_matches_to_local_superviz_ids=len(shortlist.keys() & sources.keys()),
                 shortlisted_with_sql_digest_matching_superviz_sql_or_template=sum(
                     r["sql_sha"] in known_hashes for r in shortlist.values()),
                 confirmed_by_class={k:0 for k in CLASSES},
                 status="Shortlisted, source files contain statements and their author labels. No confirmed MySQL "
                        "operation, trusted template or binding contract for these IDs. Historical stage-2 screening "
                        "and cross-source hash comparisons do not establish absence from all model split assignments.")
    return dict(superviz26=result, sqlstateguard=guard, input_sha256=digests)
