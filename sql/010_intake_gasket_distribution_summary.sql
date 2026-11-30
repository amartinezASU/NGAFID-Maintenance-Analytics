SELECT
    measures.measure_name,
    cohort.before_after,
    COUNT(*) AS flight_associations,

    ROUND((
        percentile_cont(0.25)
        WITHIN GROUP (ORDER BY measures.value)
    )::numeric, 3) AS q1,

    ROUND((
        percentile_cont(0.50)
        WITHIN GROUP (ORDER BY measures.value)
    )::numeric, 3) AS median,

    ROUND((
        percentile_cont(0.75)
        WITHIN GROUP (ORDER BY measures.value)
    )::numeric, 3) AS q3

FROM mart.intake_gasket_oil_cohort_full AS cohort

CROSS JOIN LATERAL (
    VALUES
        ('oil_pressure', cohort.mean_oil_pressure),
        ('rpm', cohort.mean_rpm),
        ('oil_temperature', cohort.mean_oil_temperature),
        ('outside_temperature', cohort.mean_outside_temperature)
) AS measures(measure_name, value)

GROUP BY measures.measure_name, cohort.before_after
ORDER BY measures.measure_name, cohort.before_after;