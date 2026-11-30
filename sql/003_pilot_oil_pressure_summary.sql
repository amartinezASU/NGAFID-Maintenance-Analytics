WITH selected_feature AS (
    SELECT
        flight_id,
        before_after,
        value,
        (
            COALESCE(eligible_for_analysis, FALSE)
            AND value IS NOT NULL
        ) AS usable
    FROM mart.flight_feature_reporting
    WHERE feature = 'E1 OilP__mean'
)
SELECT
    before_after,
    COUNT(*) AS candidate_flight_associations,

    COUNT(*) FILTER (
        WHERE usable
    ) AS eligible_flight_associations,

    COUNT(*) FILTER (
        WHERE NOT usable
    ) AS excluded_flight_associations,

    percentile_cont(0.5)
        WITHIN GROUP (ORDER BY value)
        FILTER (WHERE usable)
        AS median_flight_mean_oil_pressure

FROM selected_feature
GROUP BY before_after
ORDER BY before_after;