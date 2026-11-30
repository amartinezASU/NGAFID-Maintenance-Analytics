-- Phase 10: recording-length distributions by maintenance category and timing.
-- Read-only. No source records, features, flags, or database objects change.
--
-- This uses the SAME RPM-mean baseline and positive-maximum rule as query 013.
-- baseline_rpm_eligible: defined, eligible RPM mean; before/after only.
-- positive_rpm_sensitivity: a subset of that baseline with a finite RPM max > 0.
-- A positive maximum does NOT establish airborne flight or sensor validity.
-- Zeros within retained recordings remain included in their existing features.
--
-- n_total means all recorded sensor rows, not finite RPM observations.
-- Query 014 established that flight_length equals this row count in the import.
-- All length measures below remain in ROWS, not minutes or airborne time.
--
-- Every source category/timing group appears for both cohorts. Empty cohorts
-- have count 0 and NULL length statistics; missing statistics are not zeros.
-- With 36 categories represented before and after, expect 144 result rows.
-- These summaries do not set duration cutoffs or select a primary cohort.

WITH eligible_rpm AS (
    SELECT
        r.flight_id,
        r.maintenance_label,
        r.before_after,
        r.n_total AS recorded_rows,

        CASE
            WHEN peak.value IS NULL
              OR peak.value IN (
                  'NaN'::double precision,
                  'Infinity'::double precision,
                  '-Infinity'::double precision
              )
                THEN FALSE

            WHEN peak.value > 0
                THEN TRUE

            ELSE FALSE
        END AS positive_rpm_maximum

    FROM mart.flight_feature_reporting_full AS r

    LEFT JOIN mart.flight_feature_reporting_full AS peak
        ON r.flight_id = peak.flight_id
       AND peak.feature = 'E1 RPM__max'

    WHERE r.feature = 'E1 RPM__mean'
      AND r.before_after IN ('before', 'after')
      AND r.eligible_for_analysis IS TRUE
      AND r.value IS NOT NULL
),
source_groups AS (
    SELECT DISTINCT
        maintenance_label,
        before_after
    FROM curated.flight_meta_full
    WHERE before_after IN ('before', 'after')
),
cohort_names AS (
    SELECT cohort
    FROM (
        VALUES
            ('baseline_rpm_eligible'),
            ('positive_rpm_sensitivity')
    ) AS names(cohort)
),
cohort_members AS (
    SELECT
        flight_id,
        maintenance_label,
        before_after,
        recorded_rows,
        'baseline_rpm_eligible'::text AS cohort
    FROM eligible_rpm

    UNION ALL

    SELECT
        flight_id,
        maintenance_label,
        before_after,
        recorded_rows,
        'positive_rpm_sensitivity'::text AS cohort
    FROM eligible_rpm
    WHERE positive_rpm_maximum IS TRUE
),
distributions AS (
    SELECT
        maintenance_label,
        before_after,
        cohort,
        COUNT(*) AS cohort_associations,
        MIN(recorded_rows) AS min_recorded_rows,

        ROUND(
            (PERCENTILE_CONT(0.10) WITHIN GROUP (
                ORDER BY recorded_rows
            ))::numeric, 1
        ) AS p10_recorded_rows,

        ROUND(
            (PERCENTILE_CONT(0.25) WITHIN GROUP (
                ORDER BY recorded_rows
            ))::numeric, 1
        ) AS q1_recorded_rows,

        ROUND(
            (PERCENTILE_CONT(0.50) WITHIN GROUP (
                ORDER BY recorded_rows
            ))::numeric, 1
        ) AS median_recorded_rows,

        ROUND(
            (PERCENTILE_CONT(0.75) WITHIN GROUP (
                ORDER BY recorded_rows
            ))::numeric, 1
        ) AS q3_recorded_rows,

        ROUND(
            (PERCENTILE_CONT(0.90) WITHIN GROUP (
                ORDER BY recorded_rows
            ))::numeric, 1
        ) AS p90_recorded_rows,

        MAX(recorded_rows) AS max_recorded_rows

    FROM cohort_members
    GROUP BY maintenance_label, before_after, cohort
)
SELECT
    g.maintenance_label,
    g.before_after,
    c.cohort,
    COALESCE(b.cohort_associations, 0) AS baseline_associations,
    COALESCE(d.cohort_associations, 0) AS cohort_associations,

    ROUND(
        100.0 * COALESCE(d.cohort_associations, 0)
        / NULLIF(b.cohort_associations, 0),
        2
    ) AS retained_pct,

    d.min_recorded_rows,
    d.p10_recorded_rows,
    d.q1_recorded_rows,
    d.median_recorded_rows,
    d.q3_recorded_rows,
    d.p90_recorded_rows,
    d.max_recorded_rows

FROM source_groups AS g
CROSS JOIN cohort_names AS c

LEFT JOIN distributions AS d
    ON g.maintenance_label IS NOT DISTINCT FROM d.maintenance_label
   AND g.before_after = d.before_after
   AND c.cohort = d.cohort

LEFT JOIN distributions AS b
    ON g.maintenance_label IS NOT DISTINCT FROM b.maintenance_label
   AND g.before_after = b.before_after
   AND b.cohort = 'baseline_rpm_eligible'

ORDER BY
    g.maintenance_label,
    CASE g.before_after
        WHEN 'before' THEN 1
        WHEN 'after' THEN 2
    END,
    CASE c.cohort
        WHEN 'baseline_rpm_eligible' THEN 1
        WHEN 'positive_rpm_sensitivity' THEN 2
    END;
