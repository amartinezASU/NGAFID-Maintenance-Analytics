WITH sensor_means AS (
    SELECT
        feature,
        n_observed,
        n_total,
        (
            COALESCE(eligible_for_analysis, FALSE)
            AND value IS NOT NULL
        ) AS usable
    FROM mart.flight_feature_reporting
    WHERE RIGHT(feature, 6) = '__mean'
)
SELECT
    feature,
    COUNT(*) AS candidate_flight_associations,

    COUNT(*) FILTER (
        WHERE usable
    ) AS eligible_flight_associations,

    COUNT(*) FILTER (
        WHERE NOT usable
    ) AS excluded_flight_associations,

    ROUND(
        100.0 * COUNT(*) FILTER (WHERE usable)
        / NULLIF(COUNT(*), 0),
        2
    ) AS feature_availability_pct,

    ROUND(
        100.0 * SUM(n_observed)
        / NULLIF(SUM(n_total), 0),
        2
    ) AS recorded_reading_completeness_pct

FROM sensor_means
GROUP BY feature
ORDER BY eligible_flight_associations, feature;