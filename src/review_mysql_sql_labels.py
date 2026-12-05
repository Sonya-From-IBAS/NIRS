"""Reconcile frozen, SQL-only reviews of Superviz26 with the archived source labels."""
import argparse
from collections import Counter
import gzip
import json

from storage import ROOT, Storage, digest


VOTES = ROOT / "results/mysql_sql_text_review_v1/votes.jsonl.gz"
VOTES_SHA256 = "3b664a343c5ab2711ad6682df90004a5b20fd84cd88c8bae73dd7e18b3229a5f"
RELEASES = ("mysql-reference-study-train-v1", "mysql-reference-study-validation-v1")


def read_votes():
    votes = {}
    content = gzip.decompress(VOTES.read_bytes())
    if digest(content) != VOTES_SHA256:
        raise ValueError("Frozen review checksum differs")
    for line in content.splitlines():
        row = json.loads(line)
        if set(row) != {"key", "a", "b"} or row["key"] in votes:
            raise ValueError("Invalid or duplicate review key")
        for reviewer in ("a", "b"):
            decision = row[reviewer]
            if (set(decision) != {"label", "basis"} or decision["label"] not in {"legit", "sqli", "uncertain"}
                    or not isinstance(decision["basis"], str) or not decision["basis"].strip()):
                raise ValueError("Invalid review decision")
        votes[row["key"]] = row
    if len(votes) != 1700:
        raise ValueError("Incomplete review")
    return votes


def review_outcome(disposition, source, first, second):
    if disposition != "candidate":
        return "outside_candidate_list"
    if first != second:
        return "reviewers_differ"
    if first == "uncertain":
        return "both_uncertain"
    if first != source:
        return "source_disagrees"
    return "accepted"


def review(store, *, publish=False):
    votes = read_votes()
    with (store.write() if publish else store.connect()) as conn:
        if not publish:
            conn.execute("SET TRANSACTION READ ONLY")
        rows = conn.execute("""
            SELECT d.record_id, d.disposition, d.source_label, r.sql_sha256, r.sql_text, r.target_basis
            FROM nirs.mysql_sql_disposition d JOIN nirs.mysql_records r USING (release_id, record_id)
            WHERE d.release_id = ANY(%s) AND d.cohort IN ('open_superviz', 'train_superviz')
        """, (list(RELEASES),)).fetchall()
        if len(rows) != len(votes) or {r["sql_sha256"] for r in rows} != votes.keys():
            raise ValueError("Frozen review and source cover different SQL texts")
        decisions = Counter()
        approvals = {}
        for row in rows:
            if digest(row["sql_text"].encode("utf-8")) != row["sql_sha256"] or row["target_basis"] != "author_campaign":
                raise ValueError("Review key or author provenance mismatch")
            source = row["source_label"]
            ballot = votes[row["sql_sha256"]]
            a, b = ballot["a"], ballot["b"]
            outcome = review_outcome(row["disposition"], source, a["label"], b["label"])
            if outcome == "accepted":
                basis = f"SQL-text review v1. A: {a['basis']} B: {b['basis']}"
                approvals[row["record_id"]] = (source, basis)
            decisions[(source, outcome)] += 1
        if publish:
            # Preserve independent prior work; fail atomically on inconsistent labels or evidence.
            with conn.cursor() as cur:
                cur.executemany("""
                    INSERT INTO nirs.mysql_sql_verified_labels (record_id, sql_class, sql_basis)
                    VALUES (%s, %s, %s) ON CONFLICT (record_id) DO NOTHING
                """, [(rid, *values) for rid, values in approvals.items()])
            stored = conn.execute("""
                SELECT m.record_id, m.sql_class, v.sql_basis
                FROM nirs.mysql_sql_model_input m JOIN nirs.mysql_sql_verified_labels v USING (record_id)
                WHERE m.record_id = ANY(%s)
            """, (list(approvals),)).fetchall()
            if {r["record_id"]: (r["sql_class"], r["sql_basis"]) for r in stored} != approvals:
                raise ValueError("Stored approvals differ from the frozen review")
        return {label: {status: count for (group, status), count in sorted(decisions.items()) if group == label}
                for label in sorted({r["source_label"] for r in rows})}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--publish", action="store_true", help="Register agreed development labels in PostgreSQL")
    print(json.dumps(review(Storage(), publish=parser.parse_args().publish), indent=2))
