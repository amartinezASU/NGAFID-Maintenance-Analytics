WITH per_flight AS (
    SELECT
        flight_id,
        before_after,

        COUNT(DISTINCT feature) FILTER (
            WHERE eligible_for_analysis IS TRUE
              AND value IS NOT NULL
        ) AS usable_features,

        MAX(value) FILTER (
            WHERE feature = 'E1 OilP__mean'
        ) AS mean_oil_pressure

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

    COUNT(*) AS candidate_flight_associations,

    COUNT(*) FILTER (
        WHERE usable_features = 4
    ) AS coverage_eligible_associations,

    COUNT(*) FILTER (
        WHERE usable_features <> 4
    ) AS excluded_from_this_summary,

    percentile_cont(0.5)
        WITHIN GROUP (ORDER BY mean_oil_pressure)
        FILTER (WHERE usable_features = 4)
        AS median_flight_mean_oil_pressure

FROM per_flight
GROUP BY before_after
ORDER BY before_after;