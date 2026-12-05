"""Reconcile the SQL-text study against immutable MySQL releases and publish its membership."""
from collections import Counter
import json

from psycopg.types.json import Jsonb

from audit_mysql_cohort_quality import cohorts
from mysql_diagnostic_evaluation_data import admitted_releases
from mysql_sql_corpus import classify_rows
from register_mysql_study_training import VERSION as TRAIN_RELEASE
from register_mysql_study_validation import VERSION as OPEN_RELEASE
from storage import Storage


def publish(store):
    decisions = classify_rows(cohorts(store))
    expected = {row["id"]: row for row in decisions}
    if len(decisions) != 7928 or len(expected) != len(decisions):
        raise ValueError("Incomplete SQL-text corpus or duplicate record ID")

    diagnostic = set(admitted_releases())
    releases = [TRAIN_RELEASE, OPEN_RELEASE, *sorted(diagnostic)]
    with store.write() as conn:
        sources = conn.execute("""
            SELECT record_id, release_id, sql_sha256, metadata->>'primary_class' AS source_label
            FROM nirs.mysql_records WHERE release_id = ANY(%s)
        """, (releases,)).fetchall()
        if len(sources) != len(expected) or {s["record_id"] for s in sources} != expected.keys():
            raise ValueError("Database membership differs from the reconciliation")
        valid_releases = {"train": {TRAIN_RELEASE}, "open": {OPEN_RELEASE}, "diagnostic": diagnostic}
        records = []
        for source in sources:
            row = expected[source["record_id"]]
            cohort = row["cohort"].split("_")[0]
            if (source["release_id"] not in valid_releases[cohort] or source["source_label"] != row["label"]
                    or source["sql_sha256"] != row["sql_sha256"]):
                raise ValueError("Source release, label or SQL fingerprint differs for " + row["id"])
            records.append((row["id"], source["release_id"], row["cohort"], row["label"],
                            row["disposition"], row["reason"], row["evidence"]))
        columns = "record_id, release_id, cohort, source_label, disposition, reason, evidence"
        prior = conn.execute("SELECT count(*) AS n FROM nirs.mysql_sql_disposition WHERE release_id = ANY(%s)",
                             (releases,)).fetchone()["n"]
        if not prior:
            with conn.cursor().copy(f"COPY nirs.mysql_sql_disposition ({columns}) FROM STDIN") as copy:
                for *fields, evidence in records:
                    copy.write_row((*fields, Jsonb(evidence)))
        # An identical rerun is safe. A changed input or rule must be reviewed as a new corpus.
        stored = conn.execute(f"SELECT {columns} FROM nirs.mysql_sql_disposition WHERE release_id = ANY(%s)",
                              (releases,)).fetchall()
        stored_by_id = {r["record_id"]: tuple(r.values()) for r in stored}
        if stored_by_id != {r[0]: r for r in records}:
            raise ValueError("Stored decisions differ from this reconciliation")
        classes = {}
        for label in sorted({r["label"] for r in decisions}):
            classes[label] = dict(sorted(Counter(r["disposition"] for r in decisions if r["label"] == label).items()))
        return {"rows": len(records), "classes": classes,
                "reasons": dict(sorted(Counter(r["reason"] for r in decisions).items()))}


if __name__ == "__main__":
    store = Storage()
    store.migrate()
    print(json.dumps(publish(store), indent=2, ensure_ascii=False))
