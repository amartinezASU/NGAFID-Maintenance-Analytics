WITH flagged_rpm AS (
    SELECT
        r.flight_id,
        r.maintenance_label,
        r.before_after,
        r.value AS rpm_mean,

        CASE
            WHEN peak.value IS NULL
              OR peak.value IN (
                  'NaN'::double precision,
                  'Infinity'::double precision,
                  '-Infinity'::double precision
              )
                THEN 'maximum_needs_review'

            WHEN peak.value > 0
                THEN 'recorded_activity_present'

            ELSE 'no_recorded_positive_rpm'
        END AS rpm_review_flag

    FROM mart.flight_feature_reporting_full AS r

    LEFT JOIN mart.flight_feature_reporting_full AS peak
        ON r.flight_id = peak.flight_id
       AND peak.feature = 'E1 RPM__max'

    WHERE r.feature = 'E1 RPM__mean'
      AND r.before_after IN ('before', 'after')
      AND r.eligible_for_analysis IS TRUE
      AND r.value IS NOT NULL
),
comparison AS (
    SELECT
        maintenance_label,
        before_after,

        COUNT(*) AS baseline_associations,

        COUNT(*) FILTER (
            WHERE rpm_review_flag = 'recorded_activity_present'
        ) AS activity_present_associations,

        COUNT(*) FILTER (
            WHERE rpm_review_flag = 'no_recorded_positive_rpm'
        ) AS no_positive_rpm_associations,

        COUNT(*) FILTER (
            WHERE rpm_review_flag = 'maximum_needs_review'
        ) AS maximum_needs_review_associations,

        PERCENTILE_CONT(0.5) WITHIN GROUP (
            ORDER BY rpm_mean
        ) AS baseline_median_rpm_mean,

        PERCENTILE_CONT(0.5) WITHIN GROUP (
            ORDER BY rpm_mean
        ) FILTER (
            WHERE rpm_review_flag = 'recorded_activity_present'
        ) AS activity_present_median_rpm_mean

    FROM flagged_rpm
    GROUP BY maintenance_label, before_after
)
SELECT
    maintenance_label,
    before_after,
    baseline_associations,
    activity_present_associations,
    no_positive_rpm_associations,
    maximum_needs_review_associations,

    ROUND(
        100.0 * activity_present_associations
        / NULLIF(baseline_associations, 0),
        2
    ) AS retained_pct,

    ROUND(
        baseline_median_rpm_mean::numeric, 3
    ) AS baseline_median_rpm_mean,

    ROUND(
        activity_present_median_rpm_mean::numeric, 3
    ) AS activity_present_median_rpm_mean

FROM comparison
ORDER BY
    maintenance_label,
    CASE before_after
        WHEN 'before' THEN 1
        WHEN 'after' THEN 2
    END;