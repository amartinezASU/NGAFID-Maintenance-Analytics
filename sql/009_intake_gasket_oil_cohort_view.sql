CREATE VIEW mart.intake_gasket_oil_cohort_full AS
SELECT
    flight_id,
    before_after,

    MAX(value) FILTER (
        WHERE feature = 'E1 OilP__mean'
    ) AS mean_oil_pressure,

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

HAVING COUNT(DISTINCT feature) FILTER (
    WHERE eligible_for_analysis IS TRUE
      AND value IS NOT NULL
) = 4;

GRANT SELECT ON mart.intake_gasket_oil_cohort_full
TO ngafid_tableau;