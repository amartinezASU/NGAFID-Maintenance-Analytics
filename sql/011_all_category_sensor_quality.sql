WITH sensor_means AS (
    SELECT
        maintenance_label,
        before_after,
        feature,
        value,
        n_observed,
        n_total,
        eligible_for_analysis
    FROM mart.flight_feature_reporting_full
    WHERE before_after IN ('before', 'after')
      AND RIGHT(feature, 6) = '__mean'
),
quality_summary AS (
    SELECT
        maintenance_label,
        feature,
        before_after,

        COUNT(*) AS candidate_flight_associations,

        COUNT(*) FILTER (
            WHERE eligible_for_analysis IS TRUE
              AND value IS NOT NULL
        ) AS eligible_flight_associations,

        COUNT(*) FILTER (
            WHERE eligible_for_analysis IS NOT TRUE
               OR value IS NULL
        ) AS excluded_flight_associations,

        COUNT(*) FILTER (
            WHERE value IS NULL
        ) AS undefined_mean_values,

        COUNT(*) FILTER (
            WHERE eligible_for_analysis IS NULL
        ) AS missing_quality_records,

        SUM(n_observed) AS observed_readings,
        SUM(n_total) AS recorded_readings

    FROM sensor_means
    GROUP BY
        maintenance_label,
        feature,
        before_after
)
SELECT
    maintenance_label,
    feature,
    before_after,
    candidate_flight_associations,
    eligible_flight_associations,
    excluded_flight_associations,
    undefined_mean_values,
    missing_quality_records,

    ROUND(
        100.0 * eligible_flight_associations
        / NULLIF(candidate_flight_associations, 0),
        2
    ) AS feature_availability_pct,

    ROUND(
        100.0 * observed_readings
        / NULLIF(recorded_readings, 0),
        2
    ) AS recorded_reading_completeness_pct

FROM quality_summary
ORDER BY
    maintenance_label,
    feature,
    CASE before_after
        WHEN 'before' THEN 1
        WHEN 'after' THEN 2
    END;