-- Version 1 of the single-label, five-class target for the immutable v3 corpus.
-- Source annotations remain in membership. These columns are never model inputs.
CREATE VIEW nirs.mysql_sql_v3_targets AS
SELECT release_id, sql_sha256, split, group_id,
       CASE
           WHEN obfuscated IS TRUE THEN 'obfuscated'
           WHEN obfuscated IS NULL AND evidence ? 'auxiliary_review' THEN NULL
           ELSE sql_class
       END AS target_class,
       sql_class AS action_class, obfuscated,
       CASE
           WHEN obfuscated IS TRUE THEN 'obfuscation_confirmed'
           WHEN obfuscated IS FALSE THEN 'obfuscation_reviewed_false'
           WHEN evidence ? 'auxiliary_review' THEN 'obfuscation_ambiguous'
           ELSE 'obfuscation_unreviewed'
       END AS target_basis
FROM nirs.mysql_sql_v2_membership
WHERE release_id = 'mysql-sql-only-v3';
