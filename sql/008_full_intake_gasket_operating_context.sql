WITH per_flight AS (
    SELECT
        flight_id,
        before_after,

        COUNT(DISTINCT feature) FILTER (
            WHERE eligible_for_analysis IS TRUE
              AND value IS NOT NULL
        ) AS usable_features,

        MAX(value) FILTER (
            WHERE feature = 'E1 RPM__mean'
        ) AS mean_rpm,

        MAX(value) FILTER (
            WHERE feature = 'E1 OilT__mean'
        ) AS mean_oil_temperature,

        MAX(value) FILTER (
            WHERE feature = 'OAT__mean'
        ) AS mean_outside_temperature

    FROM mart.flight_feature_reporting_full

    WHERE maintenance_label = 'intake gasket leak/damage'
      AND before_after IN ('before', 'after')
      AND feature IN (
          'E1 OilP__mean',
          'E1 OilT__mean',
          'E1 RPM__mean',
          'OAT__mean'
      )

    GROUP BY flight_id, before_after
)

SELECT
    before_after,
    COUNT(*) AS coverage_eligible_associations,

    percentile_cont(0.5)
        WITHIN GROUP (ORDER BY mean_rpm)
        AS median_mean_rpm,

    percentile_cont(0.5)
        WITHIN GROUP (ORDER BY mean_oil_temperature)
        AS median_mean_oil_temperature,

    percentile_cont(0.5)
        WITHIN GROUP (ORDER BY mean_outside_temperature)
        AS median_mean_outside_temperature

FROM per_flight
WHERE usable_features = 4
GROUP BY before_after
ORDER BY before_after;