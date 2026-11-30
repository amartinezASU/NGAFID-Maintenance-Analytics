from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

ROOT = Path(__file__).resolve().parents[1]
BATCH_SIZE = 65_536
COVERAGE_THRESHOLD = 0.90


def scan_coverage(dataset, header, sensors, batch_size=BATCH_SIZE):
    if header.index.hasnans or not header.index.is_unique:
        raise ValueError("Missing or duplicate header IDs.")

    # Keep small count arrays, not the entire sensor dataset.
    n_flights = len(header)
    rows = np.zeros(n_flights, dtype="int64")
    finite = np.zeros((n_flights, len(sensors)), dtype="int64")
    infinite = np.zeros_like(finite)
    processed = 0

    scanner = dataset.scanner(
        columns=["Master Index"] + sensors,
        batch_size=batch_size,
        use_threads=False,
        batch_readahead=1,
        fragment_readahead=1,
    )

    for batch_number, batch in enumerate(scanner.to_batches(), start=1):
        if batch.num_rows == 0:
            continue

        ids = batch.column(0)

        if ids.null_count:
            raise ValueError("Missing sensor-row flight ID.")

        ids = ids.to_numpy(zero_copy_only=False)

        if not np.issubdtype(ids.dtype, np.integer):
            raise ValueError("Sensor-row IDs must be integers.")

        # Translate source IDs into positions in our count arrays.
        positions = header.index.get_indexer(ids)

        if (positions < 0).any():
            raise ValueError(
                "Sensor rows reference IDs absent from the header."
            )

        rows += np.bincount(positions, minlength=n_flights)

        for j, sensor in enumerate(sensors):
            values = batch.column(j + 1).to_numpy(
                zero_copy_only=False
            )

            finite[:, j] += np.bincount(
                positions[np.isfinite(values)],
                minlength=n_flights,
            )

            infinite[:, j] += np.bincount(
                positions[np.isinf(values)],
                minlength=n_flights,
            )

        processed += batch.num_rows

        if batch_number % 50 == 0:
            print(
                f"Scanned {processed:,} sensor rows...",
                flush=True,
            )

    if processed != int(rows.sum()):
        raise ValueError(
            "Scanned and assigned row totals do not reconcile."
        )

    # Numeric readings are finite, missing, or infinite.
    missing = rows[:, None] - finite - infinite

    if (missing < 0).any():
        raise ValueError(
            "Finite/missing/infinite counts do not reconcile."
        )

    coverage = np.divide(
        finite,
        rows[:, None],
        out=np.full(finite.shape, np.nan),
        where=rows[:, None] > 0,
    )

    tables = []

    for j, sensor in enumerate(sensors):
        tables.append(pd.DataFrame({
            "flight_id": header.index.to_numpy(),
            "sensor": sensor,
            "recorded_rows": rows,
            "finite_values": finite[:, j],
            "missing_values": missing[:, j],
            "infinite_values": infinite[:, j],
            "finite_coverage_pct": 100 * coverage[:, j],
            "meets_90pct_coverage": (
                (rows > 0)
                & (coverage[:, j] >= COVERAGE_THRESHOLD)
            ),
        }))

    quality = pd.concat(tables, ignore_index=True)

    metadata = (
        header[["before_after", "label"]]
        .rename(columns={"label": "maintenance_label"})
        .rename_axis("flight_id")
        .reset_index()
    )

    quality = quality.merge(
        metadata,
        on="flight_id",
        how="left",
        validate="many_to_one",
    )

    if quality.duplicated(["flight_id", "sensor"]).any():
        raise ValueError("Duplicate flight/sensor report keys.")

    return quality, rows, processed


def main():
    outputs = [
        ROOT / "reports/full_coverage_by_sensor.csv",
        ROOT / "reports/full_coverage_summary.csv",
    ]

    # Protect completed reports from accidental overwriting.
    if any(path.exists() for path in outputs):
        raise FileExistsError(
            "Full coverage outputs exist; review before rerunning."
        )

    header = pd.read_csv(
        ROOT / "data/raw/all_flights/flight_header.csv",
        index_col="Master Index",
    )

    if header[["before_after", "label"]].isna().any().any():
        raise ValueError("Missing classification metadata.")

    if not header["before_after"].isin(
        ["before", "after", "same"]
    ).all():
        raise ValueError("Unexpected maintenance-timing category.")

    types = pd.read_csv(
        ROOT / "reports/inspection/sensor_types.csv",
        index_col=0,
    )

    sensors = types.index[
        types["data_type"].eq("float64")
    ].tolist()

    if len(sensors) != 23:
        raise ValueError(
            "Expected 23 measured sensors; review the schema."
        )

    dataset = ds.dataset(
        ROOT / "data/raw/all_flights/one_parq",
        format="parquet",
    )

    expected_rows = dataset.count_rows()
    started = perf_counter()

    print(
        f"Scanning {expected_rows:,} source rows; no sampling.",
        flush=True,
    )

    quality, rows, processed = scan_coverage(
        dataset, header, sensors
    )

    if processed != expected_rows:
        raise ValueError(
            "Scan does not match the dataset row count."
        )

    # Summarize each sensor within each category and timing group.
    summary = quality.groupby(
        ["maintenance_label", "before_after", "sensor"],
        dropna=False,
    ).agg(
        candidate_flight_associations=("flight_id", "size"),
        coverage_pass_count=("meets_90pct_coverage", "sum"),
        recorded_rows=("recorded_rows", "sum"),
        finite_values=("finite_values", "sum"),
        missing_values=("missing_values", "sum"),
        infinite_values=("infinite_values", "sum"),
    ).reset_index()

    summary["coverage_fail_count"] = (
        summary["candidate_flight_associations"]
        - summary["coverage_pass_count"]
    )

    summary["coverage_pass_pct"] = (
        100 * summary["coverage_pass_count"]
        / summary["candidate_flight_associations"]
    )

    summary["reading_completeness_pct"] = (
        100 * summary["finite_values"]
        / summary["recorded_rows"].replace(0, np.nan)
    )

    # All checks finish before either report is written.
    quality.to_csv(outputs[0], index=False, mode="x")
    summary.to_csv(outputs[1], index=False, mode="x")

    print("\nFull-source coverage review completed.")
    print("Source sensor rows:", f"{processed:,}")
    print("Header associations:", f"{len(header):,}")
    print(
        "Associations with sensor rows:",
        f"{np.count_nonzero(rows):,}",
    )
    print(
        "Associations without sensor rows:",
        f"{np.count_nonzero(rows == 0):,}",
    )
    print("Flight/sensor report records:", f"{len(quality):,}")
    print(
        "Category/timing/sensor summary records:",
        f"{len(summary):,}",
    )
    print(f"Elapsed seconds: {perf_counter() - started:.1f}")

    for path in outputs:
        print("Saved:", path)

    print("No source readings were changed, removed, or filled.")
    print(
        "Coverage only: duplicate/timestep checks "
        "and final cohort selection remain."
    )


if __name__ == "__main__":
    main()