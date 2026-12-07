-- SQL-only MySQL experiments use a separate release and split registry.
CREATE TABLE nirs.mysql_sql_v2_releases (
    release_id text PRIMARY KEY,
    feature_version text NOT NULL,
    bundle_sha256 text NOT NULL CHECK (bundle_sha256 ~ '^[0-9a-f]{64}$'),
    row_count integer NOT NULL CHECK (row_count > 0),
    created_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE nirs.mysql_sql_v2_groups (
    release_id text NOT NULL REFERENCES nirs.mysql_sql_v2_releases DEFERRABLE INITIALLY DEFERRED,
    group_id text NOT NULL CHECK (length(trim(group_id)) > 0),
    split text NOT NULL CHECK (split IN ('train', 'validation', 'diagnostic', 'transfer')),
    PRIMARY KEY (release_id, group_id)
);

CREATE TABLE nirs.mysql_sql_v2_records (
    release_id text NOT NULL,
    sql_sha256 text NOT NULL CHECK (sql_sha256 ~ '^[0-9a-f]{64}$'),
    sql_text text NOT NULL CHECK (length(trim(sql_text)) > 0),
    sql_class text NOT NULL CHECK (sql_class IN ('legit', 'sqli', 'privilege', 'exfiltration')),
    obfuscated boolean,
    source text NOT NULL,
    source_id text NOT NULL,
    group_id text NOT NULL,
    evidence jsonb NOT NULL,
    PRIMARY KEY (release_id, sql_sha256),
    UNIQUE (release_id, source, source_id),
    FOREIGN KEY (release_id, group_id) REFERENCES nirs.mysql_sql_v2_groups
);

CREATE TABLE nirs.mysql_sql_v2_features (
    release_id text NOT NULL,
    sql_sha256 text NOT NULL,
    features jsonb NOT NULL CHECK (jsonb_typeof(features) = 'object' AND features <> '{}'::jsonb),
    PRIMARY KEY (release_id, sql_sha256),
    FOREIGN KEY (release_id, sql_sha256) REFERENCES nirs.mysql_sql_v2_records
);

CREATE TABLE nirs.mysql_sql_v2_active (
    singleton boolean PRIMARY KEY CHECK (singleton),
    release_id text NOT NULL REFERENCES nirs.mysql_sql_v2_releases
);

-- A transaction stages groups, rows and features, then seals them by inserting
-- their manifest. The deferred group FK prevents unsealed batches from committing.
CREATE TRIGGER mysql_sql_v2_release_immutable BEFORE UPDATE OR DELETE ON nirs.mysql_sql_v2_releases
    FOR EACH ROW EXECUTE FUNCTION nirs.reject_change();
CREATE FUNCTION nirs.mysql_sql_v2_guard_member() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    IF TG_OP <> 'INSERT' THEN
        RAISE EXCEPTION 'SQL-only release members are immutable';
    END IF;
    IF EXISTS (SELECT 1 FROM nirs.mysql_sql_v2_releases WHERE release_id = NEW.release_id) THEN
        RAISE EXCEPTION 'SQL-only release % is sealed', NEW.release_id;
    END IF;
    RETURN NEW;
END;
$$;
CREATE TRIGGER mysql_sql_v2_guard_groups BEFORE INSERT OR UPDATE OR DELETE ON nirs.mysql_sql_v2_groups
    FOR EACH ROW EXECUTE FUNCTION nirs.mysql_sql_v2_guard_member();
CREATE TRIGGER mysql_sql_v2_guard_records BEFORE INSERT OR UPDATE OR DELETE ON nirs.mysql_sql_v2_records
    FOR EACH ROW EXECUTE FUNCTION nirs.mysql_sql_v2_guard_member();
CREATE TRIGGER mysql_sql_v2_guard_features BEFORE INSERT OR UPDATE OR DELETE ON nirs.mysql_sql_v2_features
    FOR EACH ROW EXECUTE FUNCTION nirs.mysql_sql_v2_guard_member();

CREATE VIEW nirs.mysql_sql_v2_model_input AS
SELECT r.release_id, r.sql_sha256, r.sql_text, f.features, v.feature_version
FROM nirs.mysql_sql_v2_active a
JOIN nirs.mysql_sql_v2_releases v USING (release_id)
JOIN nirs.mysql_sql_v2_records r USING (release_id)
JOIN nirs.mysql_sql_v2_features f USING (release_id, sql_sha256);

CREATE VIEW nirs.mysql_sql_v2_membership AS
SELECT r.release_id, r.sql_sha256, r.sql_class, r.obfuscated, r.source, r.source_id,
       r.evidence, g.group_id, g.split
FROM nirs.mysql_sql_v2_active a
JOIN nirs.mysql_sql_v2_records r USING (release_id)
JOIN nirs.mysql_sql_v2_groups g USING (release_id, group_id);
