"""Verify a SQL-only MySQL bundle, then optionally publish it to PostgreSQL."""
import argparse
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

from psycopg.types.json import Jsonb

from assemble_mysql_sql_v2 import normalized_key
from mysql_release_features import FEATURE_VERSION, extract_features
from storage import ROOT, Storage, file_hash


RELEASE = "mysql-sql-only-v2"
BALANCED_RELEASE = "mysql-sql-only-v3"
FIELDS = {"sql_sha256", "sql_text", "sql_class", "obfuscated", "source", "source_id",
          "group_id", "split", "evidence", "features"}
CLASSES = {"legit", "sqli", "privilege", "exfiltration"}
SPLITS = {"train", "validation", "diagnostic", "transfer"}
AUTHORED = ("privilege", "exfiltration", "obfuscated")
TRANSFER_SEAL = ROOT / "results/mysql_sql_only_v2_transfer/seal.json"
OBFUSCATION_REVIEW = ROOT / "results/mysql_sql_only_v2_transfer/obfuscation_review.json"
PUBLIC_MANIFEST = ROOT / "results/mysql_superviz_balanced/selection.json"


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def unique_fields(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"duplicate JSON key {key!r}")
        obj[key] = value
    return obj


@dataclass
class Bundle:
    rows: dict
    groups: dict
    digest: str

    def summary(self, release=RELEASE):
        counts = {field: dict(sorted(Counter(row[field] for row in self.rows.values()).items()))
                  for field in ("source", "sql_class", "split")}
        return {"release_id": release, "feature_version": FEATURE_VERSION, "bundle_sha256": self.digest,
                "rows": len(self.rows), "groups": len(self.groups), **counts,
                "obfuscated": dict(Counter(str(row["obfuscated"]) for row in self.rows.values()))}


def read_bundle(path):
    rows, groups, locations = {}, {}, set()
    with Path(path).open(encoding="utf-8-sig") as file:
        for line_num, line in enumerate(file, 1):
            try:
                row = json.loads(line, object_pairs_hook=unique_fields)
                if not isinstance(row, dict) or set(row) != FIELDS:
                    raise ValueError("unexpected record fields")
                for field in ("sql_text", "source", "source_id", "group_id"):
                    if not isinstance(row[field], str) or not row[field].strip() or "\0" in row[field]:
                        raise ValueError(f"invalid {field}")
                key = sha256(row["sql_text"].encode("utf-8")).hexdigest()
                if row["sql_sha256"] != key or key in rows:
                    raise ValueError("SQL fingerprint mismatch or duplicate SQL text")
                if row["sql_class"] not in CLASSES or row["split"] not in SPLITS:
                    raise ValueError("invalid class or split")
                if row["obfuscated"] is not None and type(row["obfuscated"]) is not bool:
                    raise ValueError("obfuscated must be a boolean or null")
                if not isinstance(row["features"], dict) or not row["features"]:
                    raise ValueError("features must be a non-empty object")
                evidence = row["evidence"]
                if not isinstance(evidence, (str, dict)) or not evidence or isinstance(evidence, str) and not evidence.strip():
                    raise ValueError("missing label evidence")
                if groups.setdefault(row["group_id"], row["split"]) != row["split"]:
                    raise ValueError("a group crosses split boundaries")
                location = row["source"], row["source_id"]
                if location in locations:
                    raise ValueError("duplicate source record")
                locations.add(location)
                rows[key] = row
            except (TypeError, ValueError) as err:
                raise ValueError(f"Bad bundle line {line_num}: {err}") from err
    if not rows:
        raise ValueError("empty bundle")
    digest = sha256()
    for key in sorted(rows):
        digest.update((canonical(rows[key]) + "\n").encode("utf-8"))
    return Bundle(rows, groups, digest.hexdigest())


def check_development(bundle, release=RELEASE):
    """Prove the frozen file membership before activating a combined release."""
    ambiguous = json.loads(OBFUSCATION_REVIEW.read_text(encoding="utf-8-sig"), object_pairs_hook=unique_fields)
    if len(ambiguous) != 5 or any(not isinstance(reason, str) or not reason.strip() for reason in ambiguous.values()):
        raise ValueError("the five reviewed obfuscation decisions require individual reasons")
    for key, row in bundle.rows.items():
        if canonical(row["features"]) != canonical(extract_features(row["sql_text"])):
            raise ValueError(f"stored features differ from the versioned SQL-only extractor: {key}")
    for source in AUTHORED:
        seen = set()
        for part in ("train", "validation", "test"):
            path = ROOT / "data/authored_mysql" / source / (part + ".jsonl")
            split = "diagnostic" if part == "test" else part
            with path.open(encoding="utf-8") as file:
                for line in file:
                    original = json.loads(line)
                    key = original["record_id"]
                    row = bundle.rows.get(key)
                    if row is None or row["source"] != "authored_" + source or row["split"] != split:
                        raise ValueError(f"authored membership mismatch: {source}, {key}")
                    if key in seen or row["sql_text"] != original["sql"] or row["sql_class"] != original.get("sql_class", "legit"):
                        raise ValueError(f"authored SQL or primary label mismatch: {source}, {key}")
                    if source == "obfuscated":
                        expected = None if key in ambiguous else bool(original["obfuscated"])
                        if row["obfuscated"] is not expected:
                            raise ValueError(f"obfuscation label disagrees with reviewed source: {key}")
                    elif row["obfuscated"] is not None:
                        raise ValueError(f"missing auxiliary label was silently filled: {key}")
                    seen.add(key)
        if len(seen) != 4000:
            raise ValueError(f"incomplete authored source: {source}")
        if source == "obfuscated" and not set(ambiguous) <= seen:
            raise ValueError("a reviewed obfuscation decision is missing from its frozen source")
        pairs = {}
        with (ROOT / "data/authored_mysql" / source / "lineage.jsonl").open(encoding="utf-8") as file:
            for line in file:
                info = json.loads(line)
                key = info["record_id"]
                if key not in seen:
                    raise ValueError(f"unknown lineage record: {key}")
                group = bundle.rows[key]["group_id"]
                if pairs.setdefault(info["pair_id"], group) != group:
                    raise ValueError(f"authored pair split across groups: {key}")
        actual = {key for key, row in bundle.rows.items()
                  if row["source"] == "authored_" + source and row["split"] != "transfer"}
        if seen != actual:
            raise ValueError(f"unexpected authored development members: {source}")
    dev = [row for row in bundle.rows.values() if row["split"] != "transfer"]
    public = [r for r in dev if r["source"] == "superviz26"]
    expected = {RELEASE: {"legit": 834, "sqli": 269}, BALANCED_RELEASE: {"legit": 2000, "sqli": 2000}}
    if release not in expected:
        raise ValueError(f"unknown SQL-only release: {release}")
    expected_public = expected[release]
    if len(dev) != 12000 + sum(expected_public.values()) or Counter(r["sql_class"] for r in public) != expected_public:
        raise ValueError(f"development membership differs from the recorded totals for {release}")
    if any(r["obfuscated"] is not None for r in public):
        raise ValueError("Superviz26 development has no verified obfuscation labels")


def check_public_source(conn, bundle):
    old = conn.execute("""
        SELECT v.record_id, v.sql_text, v.sql_class
        FROM nirs.mysql_sql_model_input v JOIN nirs.mysql_sql_disposition d USING (record_id)
        WHERE d.cohort IN ('train_superviz','open_superviz') AND v.sql_class IN ('legit','sqli')
    """).fetchall()
    retained = {r["source_id"]: (r["sql_text"], r["sql_class"]) for r in bundle.rows.values()
                if r["source"] == "superviz26" and r["split"] != "transfer"}
    if len(old) != len(retained) or {r["record_id"]: (r["sql_text"], r["sql_class"]) for r in old} != retained:
        raise ValueError("Superviz26 IDs, SQL or labels differ from the approved historical database view")


def check_public_selection(bundle, manifest_path, events_path, *, version=None):
    """Prove each selected public SQL against both the reviewed selection and the original source."""
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8-sig"), object_pairs_hook=unique_fields)
    if not manifest.get("version") or not isinstance(manifest.get("records"), list):
        raise ValueError("public selection requires a version and an explicit record list")
    if version is not None:
        from review_mysql_sql_labels import read_votes
        from superviz26_balanced_review import review_event

        source_pin = json.loads((Path(manifest_path).parent / "source.json").read_bytes())["pool_sha256"]
        if (manifest["version"] != version or not events_path or manifest.get("source_pool_sha256") != source_pin
                or file_hash(Path(events_path)) != source_pin):
            raise ValueError("original public source ledger or version differs from the frozen source manifest")
        prior = read_votes()
    public = {r["source_id"]: r for r in bundle.rows.values() if r["source"] == "superviz26" and r["split"] != "transfer"}
    fields = ("source_id", "sql_sha256", "sql_class", "group_id", "split")
    selected = set()
    for candidate in manifest["records"]:
        sid = candidate.get("source_id")
        if sid not in public or sid in selected or any(candidate.get(k) != public[sid][k] for k in fields):
            raise ValueError(f"public selection and bundle membership disagree for {sid}")
        selected.add(sid)
    if not selected or selected != public.keys():
        raise ValueError("public selection must identify every development event from Superviz26")
    if not events_path:
        raise ValueError("v3 requires the original normalized public JSONL via --public-events")
    found = set()
    with Path(events_path).open(encoding="utf-8-sig") as file:
        for line in file:
            original = json.loads(line, object_pairs_hook=unique_fields)
            sid = original["source_id"]
            if sid not in selected:
                continue
            row = public[sid]
            if (sid in found or original.get("sql_text") != row["sql_text"]
                    or original.get("sql_sha256") != row["sql_sha256"] or original.get("source_label") != row["sql_class"]):
                raise ValueError(f"original public text, SHA, label or ID disagrees for {sid}")
            if version is not None:
                decision = review_event(original, prior)
                ev = row["evidence"]
                if (not decision["eligible"] or decision["label"] != row["sql_class"]
                        or decision["basis"] != ev["review_reason"] or decision["rubric"] != ev["review_rubric"]
                        or decision["mechanisms"] != ev["mechanisms"]
                        or any(ev[k] != original[k] for k in ("domain", "source_row", "template_sha256", "campaign_ids"))):
                    raise ValueError(f"public label or its recorded origin cannot be reproduced: {sid}")
            found.add(sid)
    if found != selected:
        raise ValueError(f"original public JSONL is missing {len(selected - found)} selected rows")


def check_pinned_rows(conn, bundle):
    """Leave all authored and transfer data exactly as they were in the sealed v2."""
    expected = {key: row for key, row in bundle.rows.items()
                if row["split"] == "transfer" or row["source"] != "superviz26"}
    stored = conn.execute("""
        SELECT r.sql_sha256,r.sql_text,r.sql_class,r.obfuscated,r.source,r.source_id,
               r.group_id,r.evidence,g.split,f.features
        FROM nirs.mysql_sql_v2_records r
        JOIN nirs.mysql_sql_v2_groups g USING (release_id,group_id)
        JOIN nirs.mysql_sql_v2_features f USING (release_id,sql_sha256)
        WHERE r.release_id=%s AND (g.split='transfer' OR r.source<>'superviz26')
    """, (RELEASE,))
    seen = set()
    for row in stored:
        key = row["sql_sha256"]
        if key in seen or key not in expected or canonical(expected[key]) != canonical(row):
            raise ValueError(f"v3 changes a frozen authored or transfer row: {key}")
        seen.add(key)
    if seen != expected.keys() or len(seen) != 12064:
        raise ValueError("the 12,000 authored and 64 transfer rows must be retained")


def verify_bundle(bundle, release, seal_path, manifest_path, events_path):
    check_development(bundle, release)
    transfer = verify_transfer(bundle, seal_path)
    if release == BALANCED_RELEASE:
        if transfer["rows"] != 64:
            raise ValueError("v3 must retain the 64-event v2 transfer control")
        by_form = {}
        for row in bundle.rows.values():
            fingerprint = normalized_key(row["sql_text"])
            if by_form.setdefault(fingerprint, row["split"]) != row["split"]:
                raise ValueError("normalized SQL crosses split boundaries")
        check_public_selection(bundle, manifest_path, events_path, version=release)
    return transfer


def verify_transfer(bundle, seal_path):
    """Compare the exact held-out population to its pre-evaluation seal; report coverage separately."""
    seal = json.loads(Path(seal_path).read_text(encoding="utf-8-sig"), object_pairs_hook=unique_fields)
    heldout = [row for row in bundle.rows.values() if row["split"] == "transfer"]
    keys = sorted(row["sql_sha256"] for row in heldout)
    classes = Counter(row["sql_class"] for row in heldout)
    flags = Counter({True: 0, False: 0, None: 0})
    flags.update(row["obfuscated"] for row in heldout)
    flag_names = {True: "true", False: "false", None: "unknown"}
    evidence = {
        "sha256": sha256("\n".join(keys).encode("utf-8")).hexdigest(),
        "rows": len(keys), "sql_class": dict(classes),
        "obfuscated": {flag_names[flag]: value for flag, value in flags.items() if value},
    }
    if "source_sha256" in seal:
        provenance = [canonical([r["sql_sha256"], r["source"], r["source_id"], r["group_id"],
                                 r["sql_class"], r["obfuscated"]]) for r in heldout]
        evidence["source_sha256"] = sha256("\n".join(sorted(provenance)).encode("utf-8")).hexdigest()
    for key, actual in evidence.items():
        if key not in seal or canonical(seal[key]) != canonical(actual):
            raise ValueError(f"transfer seal mismatch at {key}")
    return {**evidence, "seal_verified": True,
            "unrepresented_primary_classes": sorted(CLASSES - classes.keys()),
            "unrepresented_obfuscation_targets": [flag_names[f] for f in (True, False) if not flags[f]]}


def insert_release(conn, bundle, release=RELEASE):
    with conn.cursor().copy("COPY nirs.mysql_sql_v2_groups (release_id,group_id,split) FROM STDIN") as copy:
        for group, split in bundle.groups.items():
            copy.write_row((release, group, split))
    with conn.cursor().copy("""COPY nirs.mysql_sql_v2_records
            (release_id,sql_sha256,sql_text,sql_class,obfuscated,source,source_id,group_id,evidence)
            FROM STDIN""") as copy:
        for key, row in bundle.rows.items():
            copy.write_row((release, key, row["sql_text"], row["sql_class"], row["obfuscated"],
                            row["source"], row["source_id"], row["group_id"], Jsonb(row["evidence"])))
    with conn.cursor().copy("COPY nirs.mysql_sql_v2_features (release_id,sql_sha256,features) FROM STDIN") as copy:
        for key, row in bundle.rows.items():
            copy.write_row((release, key, Jsonb(row["features"])))
    conn.execute("""
        INSERT INTO nirs.mysql_sql_v2_releases(release_id,feature_version,bundle_sha256,row_count)
        VALUES (%s,%s,%s,%s)
    """, (release, FEATURE_VERSION, bundle.digest, len(bundle.rows)))


def verify_views(conn, bundle, release=RELEASE):
    groups = conn.execute("SELECT group_id,split FROM nirs.mysql_sql_v2_groups WHERE release_id=%s", (release,))
    if {r["group_id"]: r["split"] for r in groups} != bundle.groups:
        raise ValueError("stored group membership differs from the bundle")
    stored = conn.execute("""
        SELECT i.sql_sha256,i.sql_text,i.features,m.sql_class,m.obfuscated,m.source,m.source_id,
               m.group_id,m.split,m.evidence
        FROM nirs.mysql_sql_v2_model_input i
        JOIN nirs.mysql_sql_v2_membership m USING (release_id,sql_sha256)
        WHERE i.release_id=%s AND i.feature_version=%s
    """, (release, FEATURE_VERSION))
    seen = set()
    for row in stored:
        key = row["sql_sha256"]
        if key in seen or key not in bundle.rows or row != bundle.rows[key]:
            raise ValueError(f"working views differ from input at {key}")
        seen.add(key)
    if seen != bundle.rows.keys():
        raise ValueError("working views omit bundle records")
    # An unexpected record without features would be invisible in the join.
    total = conn.execute("SELECT count(*) AS n FROM nirs.mysql_sql_v2_records WHERE release_id=%s",
                         (release,)).fetchone()["n"]
    if total != len(seen):
        raise ValueError("incomplete record is hidden by the feature join")


def read_model_inputs(conn, split="train"):
    """Get ordered inputs for exactly one partition, without labels, provenance or QA flags."""
    if split not in SPLITS:
        raise ValueError("select one named partition")
    cursor = conn.execute("""
        SELECT i.sql_sha256,i.sql_text,i.features
        FROM nirs.mysql_sql_v2_model_input i
        JOIN nirs.mysql_sql_v2_membership m USING (release_id,sql_sha256)
        WHERE m.split=%s ORDER BY i.sql_sha256
    """, (split,))
    for row in cursor:
        yield {"sql_sha256": row["sql_sha256"], "sql_text": row["sql_text"],
               "features": {k: v for k, v in row["features"].items() if not k.startswith("qa_")}}


def activate(conn, current, release):
    if current == release:
        return
    if current is None and release == RELEASE:
        conn.execute("INSERT INTO nirs.mysql_sql_v2_active (singleton,release_id) VALUES (true,%s)", (release,))
    elif current == RELEASE and release == BALANCED_RELEASE:
        changed = conn.execute("""
            UPDATE nirs.mysql_sql_v2_active SET release_id=%s WHERE singleton AND release_id=%s
        """, (release, current))
        if changed.rowcount != 1:
            raise ValueError("the active SQL-only release changed during publication")
    else:
        raise ValueError(f"refusing SQL-only release transition {current} to {release}")


def publish(store, bundle, seal_path=TRANSFER_SEAL, *, release=RELEASE,
            manifest_path=PUBLIC_MANIFEST, events_path=None):
    transfer = verify_bundle(bundle, release, seal_path, manifest_path, events_path)
    store.migrate()
    with store.write() as conn:
        current = conn.execute("SELECT release_id FROM nirs.mysql_sql_v2_active WHERE singleton FOR UPDATE").fetchone()
        if release == RELEASE:
            check_public_source(conn, bundle)
        else:
            check_pinned_rows(conn, bundle)
        target = conn.execute("""
            SELECT feature_version,bundle_sha256,row_count FROM nirs.mysql_sql_v2_releases WHERE release_id=%s
        """, (release,)).fetchone()
        if target is None:
            insert_release(conn, bundle, release)
        elif target != {"feature_version": FEATURE_VERSION, "bundle_sha256": bundle.digest, "row_count": len(bundle.rows)}:
            raise ValueError("the existing immutable release differs from the requested bundle")
        activate(conn, current["release_id"] if current else None, release)
        verify_views(conn, bundle, release)
    return {"status": "verified_existing" if target else "published", "transfer": transfer}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--publish", action="store_true", help="migrate, import atomically, and verify both views")
    parser.add_argument("--release", choices=(RELEASE, BALANCED_RELEASE), default=RELEASE)
    parser.add_argument("--public-manifest", type=Path, default=PUBLIC_MANIFEST, help="reviewed public selection for v3")
    parser.add_argument("--public-events", type=Path, help="original normalized Superviz26 JSONL for v3")
    parser.add_argument("--transfer-seal", type=Path, default=TRANSFER_SEAL,
                        help="independently recorded expected transfer count, labels and SQL membership digest")
    args = parser.parse_args()
    bundle = read_bundle(args.bundle)
    if args.publish:
        outcome = publish(Storage(), bundle, args.transfer_seal, release=args.release,
                          manifest_path=args.public_manifest, events_path=args.public_events)
    else:
        transfer = verify_bundle(bundle, args.release, args.transfer_seal, args.public_manifest, args.public_events)
        outcome = {"status": "offline_verified", "transfer": transfer}
    print(json.dumps({**bundle.summary(args.release), **outcome}, indent=2))


if __name__ == "__main__":
    main()
