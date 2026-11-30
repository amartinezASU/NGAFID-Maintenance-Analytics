CREATE VIEW mart.flight_feature_reporting_full AS
SELECT
    f.flight_id,
    m.before_after,
    m.date_diff,
    m.flight_length,
    m.maintenance_label,
    f.feature,
    f.value,
    f.n_observed,
    f.n_total,
    q.finite_coverage_pct,
    q.eligible_for_analysis
FROM curated.flight_feature_full AS f
LEFT JOIN curated.flight_meta_full AS m
    ON f.flight_id = m.flight_id
LEFT JOIN audit.feature_quality_full AS q
    ON f.flight_id = q.flight_id
   AND f.feature = q.feature;

GRANT SELECT ON mart.flight_feature_reporting_full
TO ngafid_tableau;