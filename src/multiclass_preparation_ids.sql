-- Candidate IDs for preparing the main MySQL dataset, before group reservation
-- and assignment to train, validation or test. Read-only, pinned to the audit.
-- Historical CSV, SQLStateGuard and the diagnostic set have no input branch.
SELECT r.release_id AS version_id, r.record_id AS observation_id,
       split_part(r.source_id, ':', 1) AS source, r.domain AS application,
       r.family, r.data_role AS previous_role
FROM nirs.mysql_records AS r
WHERE r.release_id = 'mysql_90b8f1726c0ed14d01cc199c43e41a80fd3c35670c7a073936d5399bfc4b1280'
  AND split_part(r.source_id, ':', 1) IN ('superviz26', 'text_dev', 'text_400', 'operations_1200')
UNION ALL
SELECT d.dataset_version_id, d.observation_id, 'controlled-stage5', NULL::text,
       o.grouping_json->>'group_id', 'previous_scenario_corpus'
FROM nirs.dataset_members AS d
JOIN nirs.observations AS o USING (observation_id)
WHERE d.dataset_version_id = 'ds_ec2aec00a31d7cf91b7df61a4076067c1472e7873f88ad98fc562ac26cfeab60'
  AND o.context_json->'dialect'->>'availability' = 'known'
  AND o.context_json->'dialect'->>'value' = 'mysql'
  AND o.context_json->'dialect'->>'available_before_decision' = 'true';
