-- Membership decisions for the SQL-text study. Keep the original releases immutable.
CREATE TABLE nirs.mysql_sql_disposition (
    record_id text PRIMARY KEY,
    release_id text NOT NULL,
    cohort text NOT NULL,
    source_label text NOT NULL CHECK (source_label IN ('legit', 'sqli', 'privilege', 'exfiltration', 'obfuscated')),
    disposition text NOT NULL CHECK (disposition IN ('quarantine', 'unresolved', 'candidate')),
    reason text NOT NULL,
    evidence jsonb NOT NULL,
    UNIQUE (record_id, disposition),
    FOREIGN KEY (release_id, record_id) REFERENCES nirs.mysql_records (release_id, record_id)
);

CREATE VIEW nirs.mysql_sql_quarantine AS
    SELECT record_id, release_id, cohort, source_label, reason, evidence
    FROM nirs.mysql_sql_disposition WHERE disposition = 'quarantine';

CREATE VIEW nirs.mysql_sql_review AS
    SELECT d.record_id, d.release_id, d.cohort, r.sql_text, d.source_label,
           d.disposition, d.reason, d.evidence
    FROM nirs.mysql_sql_disposition d JOIN nirs.mysql_records r USING (release_id, record_id)
    WHERE d.disposition IN ('candidate', 'unresolved');

-- A source label alone cannot admit a record into a detector experiment.
CREATE TABLE nirs.mysql_sql_verified_labels (
    record_id text PRIMARY KEY,
    disposition text NOT NULL DEFAULT 'candidate' CHECK (disposition = 'candidate'),
    sql_class text NOT NULL CHECK (sql_class IN ('legit', 'sqli', 'privilege', 'exfiltration', 'obfuscated')),
    sql_basis text NOT NULL CHECK (length(trim(sql_basis)) > 0),
    FOREIGN KEY (record_id, disposition) REFERENCES nirs.mysql_sql_disposition (record_id, disposition)
);

CREATE VIEW nirs.mysql_sql_model_input AS
    SELECT d.record_id, r.sql_text, v.sql_class
    FROM nirs.mysql_sql_verified_labels v
    JOIN nirs.mysql_sql_disposition d USING (record_id, disposition)
    JOIN nirs.mysql_records r USING (release_id, record_id);
