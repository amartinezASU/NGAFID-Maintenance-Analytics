BEGIN;

CREATE TABLE curated.flight_meta_full (
    flight_id bigint PRIMARY KEY,
    before_after text NOT NULL,
    date_diff double precision,
    flight_length double precision,
    maintenance_label text,

    CHECK (before_after IN ('before', 'after', 'same'))
);

CREATE TABLE curated.flight_feature_full (
    flight_id bigint NOT NULL
        REFERENCES curated.flight_meta_full(flight_id),
    feature text NOT NULL,
    value double precision,
    n_observed bigint NOT NULL,
    n_total bigint NOT NULL,

    PRIMARY KEY (flight_id, feature),
    CHECK (n_total > 0),
    CHECK (n_observed BETWEEN 0 AND n_total)
);

CREATE TABLE audit.feature_quality_full (
    flight_id bigint NOT NULL,
    feature text NOT NULL,
    finite_coverage_pct double precision NOT NULL,
    eligible_for_analysis boolean NOT NULL,

    PRIMARY KEY (flight_id, feature),

    FOREIGN KEY (flight_id, feature)
        REFERENCES curated.flight_feature_full(flight_id, feature),

    CHECK (finite_coverage_pct BETWEEN 0 AND 100)
);

COMMIT;