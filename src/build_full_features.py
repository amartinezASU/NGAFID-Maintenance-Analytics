from pathlib import Path
from tempfile import mkdtemp
from time import perf_counter

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

ROOT = Path(__file__).resolve().parents[1]
BATCH_SIZE = 65_536
STATS = ["mean", "std", "min", "max"]
COVERAGE_THRESHOLD = 0.90


def aggregate_features(dataset, header, sensors, batch_size=BATCH_SIZE):
    shape = (len(header), len(sensors))

    rows = np.zeros(len(header), dtype="int64")
    counts = np.zeros(shape, dtype="int64")
    means = np.zeros(shape)
    m2 = np.zeros(shape)
    minima = np.full(shape, np.inf)
    maxima = np.full(shape, -np.inf)
    scanned = 0

    scanner = dataset.scanner(
        columns=["Master Index"] + sensors,
        batch_size=batch_size,
        use_threads=False,
        batch_readahead=1,
        fragment_readahead=1,
    )

    for batch_number, batch in enumerate(scanner.to_batches(), start=1):
        if not batch.num_rows:
            continue

        frame = batch.to_pandas(ignore_metadata=True)

        if frame["Master Index"].isna().any():
            raise ValueError("Missing source flight ID.")

        if not pd.api.types.is_integer_dtype(frame["Master Index"]):
            raise ValueError("Source flight IDs must be integers.")

        if np.isinf(frame[sensors].to_numpy()).any():
            raise ValueError(
                "Infinite readings found; review before aggregation."
            )

        grouped = frame.groupby("Master Index", sort=False)

        part = grouped[sensors].agg(
            ["count", "mean", "var", "min", "max"]
        )

        positions = header.index.get_indexer(part.index)

        if (positions < 0).any():
            raise ValueError("Source IDs absent from the header.")

        def values(stat):
            return (
                part.xs(stat, axis=1, level=1)[sensors]
                .to_numpy()
            )

        nb = values("count").astype("int64")
        mean_b = np.where(nb > 0, values("mean"), 0.0)
        m2_b = np.where(
            nb > 1,
            values("var") * (nb - 1),
            0.0,
        )

        na = counts[positions]
        total = na + nb
        delta = mean_b - means[positions]

        weight = np.divide(
            nb,
            total,
            out=np.zeros_like(mean_b),
            where=total > 0,
        )

        # Combine within-batch and between-batch variation.
        # Do not simply average batch standard deviations.
        m2[positions] += m2_b + delta**2 * na * weight
        means[positions] += delta * weight
        counts[positions] = total

        minima[positions] = np.fmin(
            minima[positions], values("min")
        )
        maxima[positions] = np.fmax(
            maxima[positions], values("max")
        )

        rows[positions] += (
            grouped.size()
            .reindex(part.index)
            .to_numpy()
        )

        scanned += batch.num_rows

        if batch_number % 50 == 0:
            print(
                f"Summarized {scanned:,} source rows...",
                flush=True,
            )

    if int(rows.sum()) != scanned or (m2 < 0).any():
        raise ValueError(
            "Aggregation counts or variation need review."
        )

    result = {
        "mean": np.where(counts > 0, means, np.nan),
        "std": np.sqrt(
            np.divide(
                m2,
                counts - 1,
                out=np.full(shape, np.nan),
                where=counts > 1,
            )
        ),
        "min": np.where(counts > 0, minima, np.nan),
        "max": np.where(counts > 0, maxima, np.nan),
    }

    for stat, array in result.items():
        defined = counts > (1 if stat == "std" else 0)

        if not np.isfinite(array[defined]).all():
            raise ValueError(
                f"Unexpected nonfinite calculated {stat}."
            )

    return rows, counts, result


def validate_pilot(header, sensors, rows, counts, values):
    pilot = pd.read_csv(
        ROOT / "data/derived/features_long.csv"
    )

    flags = pd.read_csv(
        ROOT / "reports/feature_quality.csv"
    ).set_index(
        ["flight_id", "feature"],
        verify_integrity=True,
    )

    if pilot.duplicated(["flight_id", "feature"]).any():
        raise ValueError(
            "Duplicate keys in the pilot reference."
        )

    id_positions = {
        int(key): i
        for i, key in enumerate(header.index)
    }

    sensor_positions = {
        name: j
        for j, name in enumerate(sensors)
    }

    checks = []

    for item in pilot.itertuples(index=False):
        sensor, stat = item.feature.rsplit("__", 1)

        i = id_positions[int(item.flight_id)]
        j = sensor_positions[sensor]
        value = values[stat][i, j]

        eligible = bool(
            counts[i, j] / rows[i] >= COVERAGE_THRESHOLD
            and np.isfinite(value)
        )

        checks.append({
            "flight_id": item.flight_id,
            "feature": item.feature,
            "full_value": value,
            "pilot_value": item.value,
            "passed": bool(
                np.isclose(
                    value,
                    item.value,
                    rtol=1e-10,
                    atol=1e-10,
                    equal_nan=True,
                )
                and counts[i, j] == item.n_observed
                and rows[i] == item.n_total
                and eligible == flags.loc[
                    (item.flight_id, item.feature),
                    "eligible_for_analysis",
                ]
            ),
        })

    validation = pd.DataFrame(checks)

    if not validation["passed"].all():
        raise ValueError(
            "Full aggregation differs from the pilot reference."
        )

    return validation


def main():
    output = ROOT / "data/derived/full_features"

    if output.exists():
        raise FileExistsError(
            "Full-feature output folder exists; review first."
        )

    header = pd.read_csv(
        ROOT / "data/raw/all_flights/flight_header.csv",
        index_col="Master Index",
    )

    if header.index.hasnans or not header.index.is_unique:
        raise ValueError("Missing or duplicate header IDs.")

    if header[["label", "before_after"]].isna().any().any():
        raise ValueError("Missing classification fields.")

    if not header["before_after"].isin(
        ["before", "after", "same"]
    ).all():
        raise ValueError(
            "Unexpected maintenance-timing category."
        )

    types = pd.read_csv(
        ROOT / "reports/inspection/sensor_types.csv",
        index_col=0,
    )

    sensors = types.index[
        types["data_type"].eq("float64")
    ].tolist()

    if len(sensors) != 23:
        raise ValueError("Expected 23 measured sensors.")

    audit = (
        pd.read_csv(
            ROOT / "reports/full_timestep_audit.csv"
        )
        .set_index("flight_id", verify_integrity=True)
        .reindex(header.index)
    )

    if audit["recorded_rows"].isna().any():
        raise ValueError(
            "Audit does not cover every header ID."
        )

    audit_flags = audit[
        ["needs_key_review", "needs_sequence_review"]
    ]

    if (
        audit_flags.isna().any().any()
        or audit_flags.any().any()
    ):
        raise ValueError(
            "Resolve flagged key/timestep issues before building."
        )

    grid = pd.MultiIndex.from_product(
        [header.index, sensors],
        names=["flight_id", "sensor"],
    )

    coverage = pd.read_csv(
        ROOT / "reports/full_coverage_by_sensor.csv"
    ).set_index(
        ["flight_id", "sensor"],
        verify_integrity=True,
    )

    if len(coverage) != len(grid):
        raise ValueError(
            "Unexpected coverage-record count."
        )

    coverage = coverage.reindex(grid)

    required_counts = [
        "recorded_rows",
        "finite_values",
        "infinite_values",
    ]

    if coverage[required_counts].isna().any().any():
        raise ValueError("Coverage report is incomplete.")

    if coverage["infinite_values"].sum() != 0:
        raise ValueError(
            "Infinite source values require review."
        )

    dataset = ds.dataset(
        ROOT / "data/raw/all_flights/one_parq",
        format="parquet",
    )

    expected_source_rows = dataset.count_rows()
    started = perf_counter()

    print(
        f"Building features from {expected_source_rows:,} rows.",
        flush=True,
    )

    rows, counts, values = aggregate_features(
        dataset, header, sensors
    )

    shape = counts.shape

    if (
        int(rows.sum()) != expected_source_rows
        or not np.array_equal(
            rows,
            audit["recorded_rows"].to_numpy(),
        )
        or not np.array_equal(
            np.broadcast_to(rows[:, None], shape),
            coverage["recorded_rows"]
            .to_numpy()
            .reshape(shape),
        )
        or not np.array_equal(
            counts,
            coverage["finite_values"]
            .to_numpy()
            .reshape(shape),
        )
        or (rows == 0).any()
    ):
        raise ValueError(
            "Full-source counts do not reconcile."
        )

    validation = validate_pilot(
        header, sensors, rows, counts, values
    )

    metadata = (
        header.rename_axis("flight_id")
        .reset_index()
        .rename(columns={"label": "maintenance_label"})
    )[
        [
            "flight_id",
            "before_after",
            "date_diff",
            "flight_length",
            "maintenance_label",
        ]
    ]

    pilot_metadata = pd.read_csv(
        ROOT / "data/derived/flight_meta.csv"
    )

    pd.testing.assert_frame_equal(
        metadata.set_index("flight_id")
        .loc[pilot_metadata["flight_id"]]
        .reset_index(),
        pilot_metadata,
        check_dtype=False,
    )

    # Write to a temporary folder first.
    # Rename it only after all output files are complete.
    staging = Path(
        mkdtemp(
            prefix=".full_features_",
            dir=output.parent,
        )
    )

    print("Writing validated outputs...", flush=True)

    try:
        metadata.to_csv(
            staging / "flight_meta.csv",
            index=False,
        )
        validation.to_csv(
            staging / "pilot_validation.csv",
            index=False,
        )

        ids = np.repeat(
            header.index.to_numpy(), len(sensors)
        )
        totals = np.repeat(rows, len(sensors))
        observed = counts.ravel()
        coverage_fraction = observed / totals

        feature_records = 0
        undefined = 0
        eligible_records = 0

        with (
            (staging / "features_long.csv").open(
                "x", encoding="utf-8", newline=""
            ) as feature_file,
            (staging / "feature_quality.csv").open(
                "x", encoding="utf-8", newline=""
            ) as quality_file,
        ):
            for number, stat in enumerate(STATS):
                names = np.tile(
                    np.array(
                        [s + "__" + stat for s in sensors],
                        dtype=object,
                    ),
                    len(header),
                )

                flat_values = values[stat].ravel()

                usable = (
                    (coverage_fraction >= COVERAGE_THRESHOLD)
                    & np.isfinite(flat_values)
                )

                pd.DataFrame({
                    "flight_id": ids,
                    "feature": names,
                    "value": flat_values,
                    "n_observed": observed,
                    "n_total": totals,
                }).to_csv(
                    feature_file,
                    index=False,
                    header=(number == 0),
                )

                pd.DataFrame({
                    "flight_id": ids,
                    "feature": names,
                    "finite_coverage_pct": np.round(
                        100 * coverage_fraction, 4
                    ),
                    "eligible_for_analysis": usable,
                }).to_csv(
                    quality_file,
                    index=False,
                    header=(number == 0),
                )

                feature_records += len(ids)
                undefined += int(
                    np.isnan(flat_values).sum()
                )
                eligible_records += int(usable.sum())

        expected_features = (
            len(header) * len(sensors) * len(STATS)
        )

        if feature_records != expected_features:
            raise ValueError(
                "Unexpected output record count."
            )

        staging.rename(output)

    except Exception:
        print(
            "Incomplete outputs retained for review at:",
            staging,
        )
        raise

    print("\nFull-source feature build completed.")
    print("Source rows:", f"{int(rows.sum()):,}")
    print("Flight associations:", f"{len(metadata):,}")
    print("Feature types:", len(sensors) * len(STATS))
    print("Feature records:", f"{feature_records:,}")
    print("Quality records:", f"{feature_records:,}")
    print("Undefined values:", f"{undefined:,}")
    print(
        "Eligible feature records:",
        f"{eligible_records:,}",
    )
    print(
        "Ineligible feature records:",
        f"{feature_records - eligible_records:,}",
    )
    print(
        "Pilot reference records passed:",
        f"{len(validation):,}",
    )
    print(
        f"Elapsed seconds: "
        f"{perf_counter() - started:.1f}"
    )
    print("Saved folder:", output)
    print(
        "All timing categories retained; "
        "no sampling or imputation."
    )
    print(
        "Pilot files and PostgreSQL were not changed."
    )


if __name__ == "__main__":
    main()