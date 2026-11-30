"""Build an offline defensive pilot from pinned research inputs. No SQL execution."""
import csv
import gzip
import hashlib
import io
import json
import re
import tarfile
from collections import Counter
from pathlib import Path
from urllib.parse import parse_qsl, unquote_to_bytes
from urllib.request import urlopen

from data_audit import TOKEN, lexical_template
from plan_mysql_family_splits import split_shape
from sql_views import KEYWORDS


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/mysql_external_pilot"
CACHE = ROOT / ".local/public_sources"
PRIVATE = ROOT / ".local/mysql_external_pilot/controlled_events.jsonl"
LEDGER = ROOT / "results/mysql_admission/members.csv.gz"
RESERVE = ROOT / "results/mysql_admission/independent/candidate_ids.csv"
REV = "16214017df2cb4bcc9d62316984c2f267368c035"
MODSEC = f"https://raw.githubusercontent.com/pralab/modsec-advlearn/{REV}/data/dataset/"
ARCHIVE = "amnesia_testbed_55085a3c.tar.gz"
ORIGINAL = "malicious_test.json"
VARIANT = "adv_test_ms_pl1_rs20_100rounds.json"
CONTROL = "legitimate_test.json"
SOURCES = {
    ARCHIVE: ("https://viterbi-web.usc.edu/~halfond/downloads/AMNESIA-Testbed.tar.gz",
              "55085a3c47c04e8d2708937f04b2834dcbd514463b6fa328c5ed7a4870facba5"),
    ORIGINAL: (MODSEC + ORIGINAL, "644392401bbda26cd2b56a9f3779f9c5497b6249b2c8fae106cf1640d11c62f8"),
    VARIANT: (MODSEC + VARIANT, "682b743d6475ca0b123a69617133dd0436a95c3171e90185b633e38467e2128b"),
    CONTROL: (MODSEC + CONTROL, "34b8588f53b432453b6d927afb42adf44e1d784151f20979fe791220718b429d"),
}
BOOK_FILES = {"legit": "bookstore_Legit_URLs.txt", "sqli": "bookstore_perParam_URLs.txt"}
BOOK_ROUTE = re.compile(r"wget http://[^/\s]+/bookstore_current/Books\.jsp\?(.*)")
APP = "library_holdings_lookup_pilot"
OP = "summarize_available_editions_by_title"
# A new, read-only application contract shared by both labels.
TEMPLATE = ("SELECT e.edition_id, COUNT(h.copy_id) AS copies FROM editions AS e "
            "LEFT JOIN holdings AS h ON h.edition_id = e.edition_id "
            "WHERE e.catalog_title = ? GROUP BY e.edition_id "
            "HAVING COUNT(h.copy_id) > 0 ORDER BY copies DESC, e.edition_id")
DETECTOR_TEMPLATE = TEMPLATE.replace("?", "'{title}'")


def digest(value):
    if isinstance(value, str):
        value = value.encode("utf-8")
    return hashlib.sha256(value).hexdigest()


def pinned(name):
    url, expected = SOURCES[name]
    dest = CACHE / name
    if dest.exists():
        data = dest.read_bytes()
    else:
        with urlopen(url, timeout=45) as response:
            data = response.read()
    if digest(data) != expected:
        raise ValueError(f"Source digest mismatch: {name}")
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
    return data


def book_value(line, label):
    match = BOOK_ROUTE.fullmatch(line)
    if not match:
        return None
    args = parse_qsl(match[1], keep_blank_values=True, errors="strict", encoding="latin-1")
    values = [value for key, value in args if key == "name"]
    if len(values) != 1:
        return None
    value = values[0]
    if label == "sqli":
        if line.count("~~~") != 1 or value.count("~~~") != 1:
            return None
        value = value.replace("~~~", "")
    elif "~~~" in line:
        return None
    return value if value.strip() else None


def diagnostic_sql(value):
    # Offline display of a bound text value for the project's rendered-SQL interface.
    # All selected source values are printable ASCII. MySQL default backslash escaping applies.
    if not value.isascii() or not value.isprintable():
        raise ValueError("Input outside the pilot rendering contract")
    literal = "'" + value.replace("\\", "\\\\").replace("'", "''") + "'"
    sql = TEMPLATE.replace("?", literal)
    tokens = [t.group() for t in TOKEN.finditer(sql) if t.lastgroup == "string"]
    if tokens != [literal]:
        raise ValueError("The diagnostic rendering must retain one text literal")
    return sql


def bookstore(data):
    pools = {}
    stats = {}
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as archive:
        for label, name in BOOK_FILES.items():
            lines = archive.extractfile("AMNESIA-Testbed/bookstore/" + name).read().splitlines()
            entries = {}
            eligible = 0
            for index, raw in enumerate(lines):
                value = book_value(raw.decode("ascii"), label)
                if value is not None:
                    eligible += 1
                    entries.setdefault(value, (index, digest(raw)))
            pools[label] = entries
            stats[label] = dict(file_rows=len(lines), field_rows=eligible, distinct_values=len(entries))
    ambiguous = pools["legit"].keys() & pools["sqli"].keys()
    per_label = min(len(entries) - len(ambiguous) for entries in pools.values())
    if not per_label:
        raise ValueError("No matched route/field for both labels")
    members, events = [], []
    for label, entries in pools.items():
        for value in sorted(entries.keys() - ambiguous, key=digest)[:per_label]:
            index, line_hash = entries[value]
            source_id = f"amnesia:{BOOK_FILES[label]}:{index}"
            event_id = "holdings-v1:" + digest(source_id)[:24]
            sql = diagnostic_sql(value)
            members.append(dict(event_id=event_id, source_id=source_id, source_row_sha256=line_hash,
                                value_sha256=digest(value), rendered_sql_sha256=digest(sql), source_label=label,
                                punctuation_in_value=int(bool(re.search(r"[^\w\s]", value))),
                                source_http_value=1, source_event_sql=0, source_driver_binds=0,
                                template_origin="authored", binding_origin="source_http_in_authored_slot",
                                role="open_development_pilot"))
            events.append(dict(id=event_id, input=dict(dialect="mysql", application=APP, operation=OP,
                               sql=sql, template=DETECTOR_TEMPLATE, parameter_types={"title": "text"},
                               parameters={"title": value}),
                               reference=dict(label=label, source_id=source_id, event_origin="authored",
                                              sql_origin="offline_display_of_bound_value",
                                              source_unit="http_test_input", execution="not_executed")))
    punctuation = {k: [r for r in members if r["source_label"] == k and r["punctuation_in_value"]]
                   for k in BOOK_FILES}
    size = min(map(len, punctuation.values()))
    matched = {r["event_id"] for rows in punctuation.values() for r in rows[:size]}
    for member in members:
        member["in_punctuation_matched_slice"] = int(member["event_id"] in matched)
    return members, events, dict(files=stats, cross_label_value_conflicts=len(ambiguous),
                                punctuation_values_by_label={k: len(v) for k, v in punctuation.items()},
                                matched_punctuation_per_label=size)


def form_bytes(text):
    return unquote_to_bytes(text.replace("+", " "))


def change_scope(before, after):
    a = list(TOKEN.finditer(before))
    b = list(TOKEN.finditer(after))
    if len(a) != len(b):
        return "other"
    changes = [(u, v) for u, v in zip(a, b) if u.group() != v.group()]
    if changes and all(u.lastgroup == v.lastgroup == "word" and u.group().upper() in KEYWORDS
                       for u, v in changes):
        return "recognized_keywords_only"
    return "other"


def waf_pairs(original, variant):
    if len(original) != len(variant):
        raise ValueError("Published WAF arrays have different lengths")
    # Only accept traceable spelling changes. Folding is a matching key, never evidence of SQL effect.
    okeys = [form_bytes(s).lower() for s in original]
    vkeys = [form_bytes(s).lower() for s in variant]
    oc, vc = Counter(okeys), Counter(vkeys)
    pairs = []
    for i, (parent, child) in enumerate(zip(original, variant)):
        key = okeys[i]
        if (parent == child or key != vkeys[i] or oc[key] != 1 or vc[key] != 1
                or form_bytes(parent) == form_bytes(child)):
            continue
        before, after = (form_bytes(s).decode("latin-1") for s in (parent, child))
        pairs.append(dict(parent_id=f"modsec:{ORIGINAL}:{i}", variant_id=f"modsec:{VARIANT}:{i}",
                          parent_sha256=digest(parent), variant_sha256=digest(child),
                          evidence="same_index_unique_decoded_ascii_casefold", parent_source_label="sqli",
                          transformation_purpose="published_adversarial_corpus",
                          standalone_change_scope=change_scope(before, after),
                          select_prefix=int(bool(re.match(r"(?i)^\s*select\b", before))),
                          mysql_event_effect="unknown",
                          template_available=0, driver_binds_available=0, admitted_obfuscated=0))
    counts = dict(source_rows=len(original), variant_rows=len(variant),
                  aligned_identical=sum(a == b for a, b in zip(original, variant)),
                  standalone_keyword_only=sum(r["standalone_change_scope"] == "recognized_keywords_only"
                                              for r in pairs),
                  select_prefix=sum(r["select_prefix"] for r in pairs),
                  pairs_with_content_evidence=len(pairs))
    return pairs, counts


def ledger_audit(events):
    texts = {TEMPLATE, DETECTOR_TEMPLATE} | {e["input"]["sql"] for e in events}
    signatures = {"sha": {digest(t) for t in texts}, "lex": {digest(lexical_template(t)) for t in texts},
                  "shape": {split_shape(t) for t in texts}}
    hits = Counter(dict.fromkeys(("raw", "lexical", "shape", "application"), 0))
    with gzip.open(LEDGER, "rt", encoding="utf-8-sig", newline="") as stream:
        count = 0
        for row in csv.DictReader(stream):
            count += 1
            hits["application"] += row["application"] == APP
            for kind, col in [("raw", "sha"), ("lexical", "lex"), ("shape", "shape")]:
                hits[kind] += bool(signatures[col].intersection((row["sql_" + col], row["template_" + col])))
    with RESERVE.open(encoding="utf-8-sig", newline="") as f:
        reserved = list(csv.DictReader(f))
    passports = json.loads((ROOT / "data/scenarios/mysql_pilot/passports.json").read_bytes())
    closed = [p for p in passports if p["reservation"] in {"diagnostic_reserved", "main_test_reserved"}]
    reserved_shapes = {split_shape(t) for p in closed for t in (p["base_template"],
                       p["base_template"].replace("?", "1"))}
    return dict(ledger_rows=count, ledger_sha256=digest(LEDGER.read_bytes()), matched_ledger_rows=dict(hits),
                distinct_pilot_signatures={k: len(v) for k, v in signatures.items()},
                reserved_template_shape_matches=len(signatures["shape"] & reserved_shapes),
                reserved_sqlstateguard=dict(Counter(r["label"] for r in reserved)),
                reserved_sqlstateguard_exact_matches=sum(r["sql_sha"] in signatures["sha"] for r in reserved),
                reserve_sha256=digest(RESERVE.read_bytes()))


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    members, events, book = bookstore(pinned(ARCHIVE))
    originals, variants = (json.loads(pinned(name)) for name in (ORIGINAL, VARIANT))
    pairs, waf = waf_pairs(originals, variants)
    positive_keys = {form_bytes(s).lower() for s in originals + variants}
    negative = json.loads(pinned(CONTROL))
    # Repeated values in the legitimate file count once. Retain controls with formatting,
    # while keeping the WAF unit distinct from an SQL operation.
    controls = {}
    for i, value in enumerate(negative):
        decoded = form_bytes(value)
        if decoded.lower() not in positive_keys and re.search(rb"[^A-Za-z0-9_\s]", decoded):
            controls.setdefault(digest(value), i)
    pilot_controls = [dict(id=f"modsec:{CONTROL}:{controls[h]}", value_sha256=h,
                           source_label="legit", unit="waf_input", sql_negative_control=0)
                      for h in sorted(controls)[:len(pairs)]]
    waf.update(legitimate_file_rows=len(negative), distinct_legitimate_values=len(set(negative)),
               legitimate_punctuation_controls=len(pilot_controls))
    audit = ledger_audit(events)
    summary = dict(sources={n: dict(url=u, sha256=h) for n, (u, h) in SOURCES.items()},
                   bookstore=book, controlled_application=APP, controlled_operation=OP,
                   controlled_labels=dict(Counter(r["source_label"] for r in members)),
                   controlled_prepared_template=TEMPLATE, controlled_detector_template=DETECTOR_TEMPLATE,
                   controlled_role="open_development_pilot",
                   modsec=waf, registered_overlap=audit,
                   original_http_waf_sql_overlap=None, admitted_closed_validation=0,
                   admitted_main_test=0, admitted_independent_diagnostic=0, admitted_obfuscated=0)
    OUT.mkdir(parents=True, exist_ok=True)
    PRIVATE.parent.mkdir(parents=True, exist_ok=True)
    PRIVATE.write_text("".join(json.dumps(e, ensure_ascii=True) + "\n" for e in events), encoding="utf-8")
    write_csv(OUT / "bookstore_members.csv", members)
    write_csv(OUT / "waf_pairs.csv", pairs)
    write_csv(OUT / "waf_controls.csv", pilot_controls)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(dict(controlled=summary["controlled_labels"], waf=waf, ledger=audit), indent=2))


if __name__ == "__main__":
    main()
