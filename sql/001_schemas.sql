-- Prepared data, reporting views, and quality information
CREATE SCHEMA IF NOT EXISTS curated;
CREATE SCHEMA IF NOT EXISTS mart;
CREATE SCHEMA IF NOT EXISTS audit;

-- One row per source flight association
CREATE TABLE IF NOT EXISTS curated.flight_meta(
    flight_id BIGINT PRIMARY KEY,
    before_after text NOT NULL,
    date_diff double precision,
    flight_length double precision,
    maintenance_label text,

    CHECK (before_after IN ('before', 'after', 'same'))
);

-- One row per flight association and feature
CREATE TABLE IF NOT EXISTS curated.flight_feature(
    flight_id BIGINT NOT NULL REFERENCES curated.flight_meta(flight_id),
    feature text NOT NULL,
    value double precision,
    n_observed bigint NOT NULL,
    n_total bigint NOT NULL,

    PRIMARY KEY (flight_id, feature),
    CHECK (n_total >= 0),
    CHECK (n_observed BETWEEN 0 AND n_total)
);

-- Coverage and eligibility for each feature record.
CREATE TABLE IF NOT EXISTS audit.feature_quality (
    flight_id bigint NOT NULL,
    feature text NOT NULL,
    finite_coverage_pct double precision NOT NULL,
    eligible_for_analysis boolean NOT NULL,

    PRIMARY KEY (flight_id, feature),
    FOREIGN KEY (flight_id, feature) REFERENCES curated.flight_feature(flight_id, feature),
    CHECK (finite_coverage_pct BETWEEN 0 AND 100)
);