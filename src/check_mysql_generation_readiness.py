"""Reconcile the existing MySQL policy pairs and review the masking evidence."""
import csv
import gzip
import hashlib
import json
import re
import subprocess
from tempfile import TemporaryDirectory
from collections import Counter, defaultdict
from pathlib import Path

import audit_mysql_external_pilot as external
import review_mysql_parent_pairs as historical
import review_superviz26_masking as superviz
from mysql_effect_pilot import DATA, OUT as EFFECT_RESULTS, admitted_pairs, digest, verify_splits
from plan_mysql_family_splits import LEVELS, emit_csv, load_plan, read_lines
from prepare_mysql_first_batch import load_json, write_json
from prepare_mysql_pair_pilot import render


SCENARIOS = DATA.parent
ROOT = SCENARIOS.parents[1]
OUT = ROOT / "results/mysql_generation_readiness"
FAMILIES = {
    "privilege": {"scope_no": "P01", "recipient": "P02", "as_of": "P07"},
    "exfiltration": {"scope_no": "E02", "recipient": "E05", "as_of": "E-expiry"},
}
# SQL complexity reviewed against the rubric in mysql_scenario_family_catalog.md.
# Both third forms reduce to a single-table filter under the documented fixture.
FORM_LEVELS = {"herbarium_index": ("easy", "medium", "easy"),
               "audio_inventory": ("easy", "medium", "easy")}
LEVEL_CODES = dict(zip(LEVELS, ("easy", "medium", "hard"), strict=True))


def table(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def save_rows(name, rows):
    emit_csv(OUT / name, list(rows[0]), rows)


def official_counts():
    batch = SCENARIOS / "mysql_batch02"
    manifest = load_json(batch / "manifest.json")
    if any(digest(SCENARIOS / name) != expected for name, expected in manifest["sha256"].items()):
        raise ValueError("Official batch source changed")
    records = {r["id"]: r for name in manifest["observation_sources"] for r in read_lines(SCENARIOS / name)}
    pairs = defaultdict(list)
    for m in table(batch / "training_membership.csv"):
        if m["role"] != "train" or m["admission"] != "accepted":
            raise ValueError("Official membership changed")
        src = records[m["id"]]
        ref = src["reference"]
        if src["pair"] != m["pair"] or ref["supported_class"] != m["label"]:
            raise ValueError("Official reference mismatch")
        pairs[m["pair"]].append((m["family"], LEVEL_CODES[ref["level"]], m["label"]))
    counts = Counter()
    for sides in pairs.values():
        if (len(sides) != 2 or len({s[:2] for s in sides}) != 1 or
                {s[2] for s in sides} not in ({"legit", "privilege"}, {"legit", "exfiltration"})):
            raise ValueError("Incomplete official pair")
        counts[sides[0][:2]] += 1
    return counts


def ledger_overlap(fit):
    own = {r["id"]: r for r in fit}
    path = ROOT / "results/mysql_admission/members.csv.gz"
    with gzip.open(path, "rt", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    signatures = defaultdict(set)
    seen = set()
    for r in rows:
        if r["id"] in own:
            item = own[r["id"]]
            if (r["label"] != item["target"] or r["source"] != "effect_pilot"
                    or r["sql_sha"] != external.digest(item["input"]["sql"])
                    or r["template_sha"] != external.digest(item["input"]["template"])):
                raise ValueError("Supplement identity changed in ledger")
            seen.add(r["id"])
            for col in ("sha", "lex", "shape"):
                signatures[col].update((r["sql_" + col], r["template_" + col]))
    if own.keys() != seen:
        raise ValueError("Missing supplement ID in ledger")
    hits = {col: sum(r["id"] not in own and bool(keys.intersection((r["sql_"+col], r["template_"+col])))
                     for r in rows) for col, keys in signatures.items()}
    return dict(ledger_rows=len(rows), excluded_self_ids=len(seen), other_matching_rows=hits)


def failed_policy_axes(item, mapping):
    request, policy = item["request"], item["policy"]
    if set(request) != mapping.keys() or set(policy) != set(mapping.values()):
        raise ValueError("Incomplete policy or request")
    return [axis for axis, field in mapping.items()
            if (request[axis] > policy[field] if axis == "as_of" else request[axis] != policy[field])]


def policy_pairs():
    plan = load_plan()
    catalog, reference = (load_json(DATA / n) for n in ("contracts.json", "reference.json"))
    for path, expected in load_json(EFFECT_RESULTS / "run.json")["sha256"].items():
        if digest(SCENARIOS / path) != expected:
            raise ValueError(f"Effect pilot provenance changed: {path}")
    fit = read_lines(DATA / "development_fit.jsonl")
    held = read_lines(DATA / "unseen_development_app.jsonl")
    verification = verify_splits(admitted_pairs(), fit + held, catalog)
    pairs = defaultdict(list)
    for r in fit:
        pairs[r["pair"]].append(r)
    checked = []
    for pair_id, sides in sorted(pairs.items()):
        if len(sides) != 2:
            raise ValueError(f"Incomplete pair {pair_id}")
        benign, attack = sorted(sides, key=lambda r: r["target"] != "legit")
        i = attack["input"]
        app, route = i["application"], i["operation"]
        spec = catalog["applications"][app]
        mechanism = reference[app][route]
        if (benign["target"] != "legit" or attack["target"] != mechanism or
                not spec["routes"][route]["effect"] or spec["role"] != "development_fit"):
            raise ValueError(f"Invalid route or reference for {pair_id}")
        form = spec["forms"].index(i["template"])
        for r in (benign, attack):
            x = r["input"]
            if (x["application"] != app or x["operation"] != route or x["template"] != i["template"]
                    or x["dialect"] != "mysql-8.4" or r["role"] != spec["role"] or r["group"] != app
                    or x["technical_permission"] != route or not x["actor_role"] or x["operation_version"] != 1
                    or x["parameter_origin"] != "scenario_provided" or x["values"] != [x["request"]["scope_no"]]
                    or x["parameter_contract"] != [{"name": "scope_no", "type": "INT"}]
                    or render(x["template"], x["values"]) != x["sql"]):
                raise ValueError(f"Invalid MySQL contract for {r['id']}")
        failed = failed_policy_axes(i, catalog["request_to_policy"])
        if failed_policy_axes(benign["input"], catalog["request_to_policy"]) or len(failed) != 1:
            raise ValueError(f"Reference does not follow policy: {pair_id}")
        axis, = failed
        if pair_id != f"{app}/{route}/{form+1}/{axis}":
            raise ValueError(f"Wrong pair or policy axis: {pair_id}")
        family = FAMILIES[mechanism][axis]
        allocated = plan[family]["applications"].split(",")
        if app in allocated or plan[family]["role"] != "train":
            raise ValueError("Changed quota plan, review application and capacity before admission")
        checked.append(dict(pair=pair_id, legit_id=benign["id"], attack_id=attack["id"], mechanism=mechanism,
                            application=app, operation=route, form=form+1, level=FORM_LEVELS[app][form],
                            failed_policy_axis=axis, closest_quota_family=family,
                            allocated_applications="|".join(allocated),
                            decision="development_only_application_outside_frozen_family", counted_pairs=0))
    accepted = official_counts()
    candidates = Counter((r["closest_quota_family"], r["level"]) for r in checked)
    balance = []
    for family, q in plan.items():
        for level in ("easy", "medium", "hard"):
            target = int(q[level])
            used = accepted[family, level]
            balance.append(dict(family=family, role=q["role"], level=level, target_pairs=target,
                                accepted_pairs=used, supplement_reviewed=candidates[family, level],
                                supplement_admitted=0, remaining_pairs=target-used))
    return checked, balance, verification, ledger_overlap(fit)


def verify_snapshot(fresh, path):
    canonical = [{k: str(v) for k, v in r.items()} for r in fresh]
    if canonical != table(path):
        raise ValueError(f"Evidence differs from snapshot: {path.name}")


def source_field_review():
    archive = ROOT / ".local/zenodo_20139451/sqlia_cleaned_dataset_package.rar"
    if hashlib.md5(archive.read_bytes()).hexdigest() != "445b511bfe2b750f9c59b7d7788f52ad":
        raise ValueError("Zenodo archive changed")
    members = subprocess.check_output(["tar", "-tf", str(archive)], text=True, timeout=30).splitlines()
    expected = {"sqlia_dataset_unique_clean.csv", "sqlia_train.csv", "sqlia_val.csv", "sqlia_test.csv"}
    members = [m for m in members if m.endswith(".csv")]
    if set(members) != {"sqlia_cleaned_dataset_package/" + name for name in expected}:
        raise ValueError("Unexpected Zenodo file list")
    counts = {}
    with TemporaryDirectory() as temp:
        subprocess.run(["tar", "-xf", str(archive), "-C", temp, *members], check=True, timeout=40)
        for name in members:
            with (Path(temp) / name).open(encoding="utf-8-sig", newline="") as f:
                reader = csv.DictReader(f)
                if set(reader.fieldnames) != {"sentence", "sentence_norm", "label"}:
                    raise ValueError("New source fields need review")
                counts[Path(name).name] = sum(1 for _ in reader)
    return counts


def review_forms():
    packet = SCENARIOS / "mysql_pilot/independent_review"
    blank = table(packet / "answers_blank.csv")
    ids = {r["card_id"] for r in blank}
    if len(ids) != 60:
        raise ValueError("Unexpected reviewer card set")
    for directory in (packet, ROOT / ".local/mysql_independent_review"):
        for f in directory.glob("*.csv"):
            for r in table(f):
                if "masking_evidence_ref" in r and any(v for k, v in r.items() if k != "card_id"):
                    raise ValueError(f"Review submitted evidence in {f.name} before using the old verdict")
    return len(ids)


def masking_partitions():
    # The O-family catalogue is currently maintained in this Markdown table.
    catalog = (ROOT / "docs/mysql_scenario_family_catalog.md").read_text(encoding="utf-8")
    links = re.findall(r"^\| (O\d+)\.[^\n]*?\| ([PE]\d+) \|\s*$", catalog, re.MULTILINE)
    if not links or len({code for code, _ in links}) != len(links):
        raise ValueError("Incomplete or ambiguous masking family mappings")
    plan = load_plan()
    return [dict(masking_family=code, parent_family=parent, inherited_role=plan[parent]["role"],
                 allocated_applications=plan[parent]["applications"]) for code, parent in links]


def masking():
    pilot = SCENARIOS / "mysql_pilot"
    inventory = ROOT / "results/mysql_admission"
    with gzip.open(inventory / "members.csv.gz", "rt", encoding="utf-8-sig", newline="") as f:
        ledger = {r["id"]: r for r in csv.DictReader(f)}
    results = []

    def note(source, oid, parent, control, mechanism, intent, effect, template, bindings):
        accepted = bool(parent and control and mechanism and intent in {"event_demonstrated", "source_method_at_event"}
                        and effect == "verified" and template and bindings)
        results.append(dict(source=source, variant_id=oid, parent_id=parent, paired_sql_control=control,
                            original_mechanism=mechanism, evidence_of_masking=intent, same_mysql_effect=effect,
                            configured_template=int(template), separate_parameters=int(bindings),
                            admitted_for_obfuscated_pairs=int(accepted)))

    historic = historical.verified_rows()
    verify_snapshot(historic, pilot / "historical_pair_review.csv")
    for r in historic:
        entry = ledger[r["variant_id"]]
        if (not int(r["violation_verified"]) or not int(r["same_operation_and_context"])
                or not int(r["same_method_in_allowed_control"]) or int(r["masking_confirmed"])
                or entry["label"] != r["mechanism"] or entry["parent"] != r["parent_id"]):
            raise ValueError("Revisit historical evidence")
        note("historical_mysql", r["variant_id"], r["parent_id"], r["allowed_control_id"], r["mechanism"],
             r["masking_evidence"], "verified", int(entry["has_template"]), int(entry["has_supplied_params"]))

    source = load_json(pilot / "masking_sources.json")["superviz26"]
    public = superviz.review(superviz.select(superviz.candidates(source)))
    verify_snapshot(public, pilot / "superviz26_review_30.csv")
    crosswalk = {r["source_occurrence"]: r for r in table(inventory / "masking_crosswalk.csv")}
    for r in public:
        key = f"sv26:{r['domain']}:{r['cached_row']}"
        link = crosswalk[key]
        entry = ledger[link["release_id"]]
        if (entry["sql_sha"] != link["sql_sha"] or link["sql_sha"] != r["sql_sha256"] or
                r["linked_pre_transformation_attack"] != "absent_in_checked_sources" or
                r["same_malicious_effect"] != "unverified" or r["obfuscated_accepted"]):
            raise ValueError("Revisit Superviz26 linkage")
        note("superviz26", key, "", "", r["source_class"], "source_method_at_event", "unknown",
             r["configured_template_found"], int(entry["has_supplied_params"]))

    originals, variants, negatives = [json.loads(external.pinned(n))
                                      for n in (external.ORIGINAL, external.VARIANT, external.CONTROL)]
    linked, _ = external.waf_pairs(originals, variants)
    verify_snapshot(linked, external.OUT / "waf_pairs.csv")
    controls = table(external.OUT / "waf_controls.csv")
    attack_keys = {external.form_bytes(s).lower() for s in originals + variants}
    for r in controls:
        prefix, idx = r["id"].rsplit(":", 1)
        text = negatives[int(idx)]
        if (prefix != "modsec:" + external.CONTROL or external.digest(text) != r["value_sha256"]
                or external.form_bytes(text).lower() in attack_keys or r["sql_negative_control"] != "0"):
            raise ValueError("Unexpected WAF control")
    for r in linked:
        note("modsec", r["variant_id"], r["parent_id"], "", r["parent_source_label"],
             r["transformation_purpose"], r["mysql_event_effect"], r["template_available"], r["driver_binds_available"])
    aliases = [r for r in read_lines(pilot / "development_pairs.jsonl")
               if r["reference"]["sample_use"] == "alias_invariance_control"]
    if any(not r["reference"]["parent_id"] or r["reference"]["supported_class"] == "obfuscated" for r in aliases):
        raise ValueError("Revisit alias-control classification")
    stats = dict(reviewed_variants=dict(Counter(r["source"] for r in results)),
                 accepted=sum(r["admitted_for_obfuscated_pairs"] for r in results),
                 historical_expression_changes=sum(r["representation_change"] ==
                     "changed_expression_original_value_restored" for r in historic),
                 historical_matched_controls=len({r["allowed_control_id"] for r in historic}),
                 distinct_waf_controls=len({r["value_sha256"] for r in controls}),
                 blank_review_cards=review_forms(),
                 alias_control_records=len(aliases), zenodo_rows=source_field_review())
    return results, stats


def main():
    pairs, balances, applications, overlap = policy_pairs()
    OUT.mkdir(parents=True, exist_ok=True)
    candidates, evidence = masking()
    partitions = masking_partitions()
    evidence["catalog_families_by_parent_role"] = dict(Counter(p["inherited_role"] for p in partitions))
    save_rows("supplement_pairs.csv", pairs)
    save_rows("quota_balance.csv", balances)
    save_rows("masking_evidence.csv", candidates)
    save_rows("masking_families.csv", partitions)
    write_json(OUT / "summary.json", dict(policy_pairs_reviewed=dict(Counter(r["mechanism"] for r in pairs)),
               quota_pairs_added=sum(r["counted_pairs"] for r in pairs), verified_pilot_groups=applications,
               supplement_overlap=overlap,
               masking=evidence))
    print(json.dumps(evidence, indent=2))


if __name__ == "__main__":
    main()
