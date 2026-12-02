-- Versioned SQLi/MySQL research release; historical observations/runs are immutable.
CREATE TABLE nirs.mysql_releases (
 release_id text PRIMARY KEY, specification jsonb NOT NULL,
 code_artifact text NOT NULL REFERENCES nirs.artifacts,
 created_at timestamptz NOT NULL DEFAULT now()
);
CREATE TABLE nirs.mysql_sources (
 source_id text PRIMARY KEY, provenance jsonb NOT NULL
);
CREATE TABLE nirs.mysql_operations (
 release_id text NOT NULL REFERENCES nirs.mysql_releases,
 operation_id text NOT NULL, template_sql text NOT NULL,
 parameter_types jsonb NOT NULL, provenance jsonb NOT NULL,
 PRIMARY KEY(release_id,operation_id)
);
CREATE TABLE nirs.mysql_records (
 release_id text NOT NULL REFERENCES nirs.mysql_releases,
 record_id text NOT NULL, source_id text NOT NULL REFERENCES nirs.mysql_sources,
 domain text NOT NULL, family text NOT NULL, sql_text text NOT NULL,
 sql_sha256 text NOT NULL, operation_id text,
 parameters jsonb, parameter_origin text NOT NULL CHECK(parameter_origin IN ('provided','recovered','absent')),
 target smallint NOT NULL CHECK(target IN(0,1)),
 target_basis text NOT NULL CHECK(target_basis IN('author_campaign','controlled_intent')),
 structure_reference boolean, data_role text NOT NULL,
 metadata jsonb NOT NULL,
 PRIMARY KEY(release_id,record_id),
 FOREIGN KEY(release_id,operation_id) REFERENCES nirs.mysql_operations
);
CREATE INDEX mysql_records_role ON nirs.mysql_records(release_id,data_role,domain);
CREATE TABLE nirs.mysql_models (
 release_id text NOT NULL REFERENCES nirs.mysql_releases, model_name text NOT NULL,
 artifact_id text NOT NULL REFERENCES nirs.artifacts,
 input_mode text NOT NULL CHECK(input_mode IN('historical','sql','context')),
 role text NOT NULL CHECK(role IN('primary','challenger','baseline')),
 provenance jsonb NOT NULL,
 PRIMARY KEY(release_id,model_name)
);
CREATE UNIQUE INDEX mysql_one_primary ON nirs.mysql_models(release_id) WHERE role='primary';
CREATE TABLE nirs.mysql_active_release (
 scope text PRIMARY KEY CHECK(scope='sqli_mysql'),
 release_id text NOT NULL REFERENCES nirs.mysql_releases
);
CREATE TABLE nirs.mysql_checks (
 check_id text PRIMARY KEY, release_id text NOT NULL REFERENCES nirs.mysql_releases,
 model_name text NOT NULL, suite text NOT NULL, metrics jsonb NOT NULL,
 specification jsonb NOT NULL, created_at timestamptz NOT NULL DEFAULT now(),
 FOREIGN KEY(release_id,model_name) REFERENCES nirs.mysql_models
);
CREATE TABLE nirs.mysql_predictions (
 check_id text NOT NULL REFERENCES nirs.mysql_checks,
 release_id text NOT NULL, record_id text NOT NULL,
 prediction smallint NOT NULL CHECK(prediction IN(0,1)), score double precision NOT NULL,
 PRIMARY KEY(check_id,record_id),
 FOREIGN KEY(release_id,record_id) REFERENCES nirs.mysql_records
);
CREATE TABLE nirs.mysql_quarantine (
 release_id text NOT NULL REFERENCES nirs.mysql_releases, record_id text NOT NULL,
 reason text NOT NULL, raw_json text NOT NULL, PRIMARY KEY(release_id,record_id)
);
CREATE VIEW nirs.current_mysql_records AS
 SELECT r.* FROM nirs.mysql_records r JOIN nirs.mysql_active_release a USING(release_id);
CREATE VIEW nirs.current_mysql_models AS
 SELECT m.* FROM nirs.mysql_models m JOIN nirs.mysql_active_release a USING(release_id);
