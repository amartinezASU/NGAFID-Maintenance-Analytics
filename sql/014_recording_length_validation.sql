-- Phase 10: recording-length validation. Read-only; no database changes.
--
-- One row per metadata association is examined. The RPM mean feature supplies
-- n_total (all recorded sensor rows), NOT n_observed (finite RPM readings).
-- The feature key is unique, so this join does not multiply associations.
-- No RPM-value or feature-eligibility filter is applied: this is a structural
-- check, not a decision to include a recording in an analysis cohort.
--
-- All three timing groups are checked. Including 'same' here does not put it
-- back into the before/after analytical cohort.
--
-- Even a perfect match establishes agreement with recorded row counts only.
-- It does NOT prove elapsed seconds, airborne duration, or flight activity.

WITH length_review AS (
    SELECT
        m.flight_id,
        m.before_after,
        f.n_total,

        CASE
            WHEN f.n_total IS NULL
                THEN 'missing_recorded_count'

            WHEN m.flight_length IS NULL
              OR m.flight_length IN (
                  'NaN'::double precision,
                  'Infinity'::double precision,
                  '-Infinity'::double precision
              )
              OR m.flight_length <= 0
                THEN 'invalid_source_length'

            WHEN m.flight_length = f.n_total
                THEN 'matching_length'

            ELSE 'different_length'
        END AS length_review_status

    FROM curated.flight_meta_full AS m

    LEFT JOIN curated.flight_feature_full AS f
        ON m.flight_id = f.flight_id
       AND f.feature = 'E1 RPM__mean'
)
SELECT
    before_after,
    COUNT(*) AS flight_associations,

    COUNT(*) FILTER (
        WHERE length_review_status = 'matching_length'
    ) AS matching_lengths,

    COUNT(*) FILTER (
        WHERE length_review_status = 'different_length'
    ) AS different_lengths,

    COUNT(*) FILTER (
        WHERE length_review_status = 'invalid_source_length'
    ) AS invalid_source_lengths,

    COUNT(*) FILTER (
        WHERE length_review_status = 'missing_recorded_count'
    ) AS missing_recorded_counts,

    MIN(n_total) AS shortest_recording_rows,

    PERCENTILE_CONT(0.5) WITHIN GROUP (
        ORDER BY n_total
    ) AS median_recording_rows,

    MAX(n_total) AS longest_recording_rows

FROM length_review
GROUP BY before_after
ORDER BY
    CASE before_after
        WHEN 'before' THEN 1
        WHEN 'after' THEN 2
        WHEN 'same' THEN 3
    END;
