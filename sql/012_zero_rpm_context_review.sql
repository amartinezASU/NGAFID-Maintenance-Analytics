WITH zero_rpm AS (
    SELECT
        flight_id,
        maintenance_label,
        before_after,
        n_total
    FROM mart.flight_feature_reporting_full
    WHERE before_after IN ('before', 'after')
      AND feature = 'E1 RPM__mean'
      AND eligible_for_analysis IS TRUE
      AND value = 0
)
SELECT
    z.flight_id,
    z.maintenance_label,
    z.before_after,
    z.n_total AS recorded_rows,

    SPLIT_PART(f.feature, '__', 1) AS sensor,

    MAX(f.value) FILTER (
        WHERE RIGHT(f.feature, 6) = '__mean'
    ) AS mean_value,

    MAX(f.value) FILTER (
        WHERE RIGHT(f.feature, 5) = '__max'
    ) AS maximum_value,

    MAX(f.n_observed) FILTER (
        WHERE RIGHT(f.feature, 6) = '__mean'
    ) AS observed_readings,

    MAX(f.finite_coverage_pct) FILTER (
        WHERE RIGHT(f.feature, 6) = '__mean'
    ) AS finite_coverage_pct,

    BOOL_OR(f.eligible_for_analysis) FILTER (
        WHERE RIGHT(f.feature, 6) = '__mean'
    ) AS mean_eligible_for_analysis

FROM zero_rpm AS z
JOIN mart.flight_feature_reporting_full AS f
    ON f.flight_id = z.flight_id

WHERE f.feature IN (
    'E1 RPM__mean',   'E1 RPM__max',
    'IAS__mean',      'IAS__max',
    'E1 FFlow__mean', 'E1 FFlow__max',
    'E1 OilP__mean',  'E1 OilP__max'
)

GROUP BY
    z.flight_id,
    z.maintenance_label,
    z.before_after,
    z.n_total,
    SPLIT_PART(f.feature, '__', 1)

ORDER BY
    recorded_rows DESC,
    z.flight_id,
    sensor;