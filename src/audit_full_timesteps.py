from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

ROOT = Path(__file__).resolve().parents[1]
BATCH_SIZE = 65_536


def audit_keys(dataset, header, expected, batch_size=BATCH_SIZE):
    if header.index.hasnans or not header.index.is_unique:
        raise ValueError("Missing or duplicate header IDs.")

    expected = np.asarray(expected, dtype="int64")
    n_flights = len(header)

    if len(expected) != n_flights or (expected < 0).any():
        raise ValueError("Invalid expected row counts.")

    # Reserve a separate section for each flight's timestep values.
    offsets = np.zeros(n_flights, dtype="int64")
    offsets[1:] = np.cumsum(expected[:-1])

    buffer = np.empty(int(expected.sum()), dtype="int64")
    written = np.zeros(n_flights, dtype="int64")
    recorded = np.zeros(n_flights, dtype="int64")
    missing = np.zeros(n_flights, dtype="int64")
    negative = np.zeros(n_flights, dtype="int64")
    scanned = 0

    scanner = dataset.scanner(
        columns=["Master Index", "timestep"],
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
            raise ValueError("Missing flight IDs in source keys.")

        ids = ids.to_numpy(zero_copy_only=False)

        if not np.issubdtype(ids.dtype, np.integer):
            raise ValueError("Flight IDs must be integers.")

        positions = header.index.get_indexer(ids)

        if (positions < 0).any():
            raise ValueError(
                "Source keys contain IDs absent from the header."
            )

        time_column = batch.column(1)
        valid = time_column.is_valid().to_numpy(
            zero_copy_only=False
        )

        # This temporary placeholder is masked out below.
        # Missing timesteps are counted, never treated as observed zeros.
        times = time_column.fill_null(0).to_numpy(
            zero_copy_only=False
        )

        if not np.issubdtype(times.dtype, np.integer):
            raise ValueError(
                "Timestep must have an integer source type."
            )

        recorded += np.bincount(
            positions, minlength=n_flights
        )
        missing += np.bincount(
            positions[~valid], minlength=n_flights
        )
        negative += np.bincount(
            positions[valid & (times < 0)],
            minlength=n_flights,
        )

        # Only valid nonnegative keys enter the sequence calculation.
        # Original source records remain unchanged.
        usable = valid & (times >= 0)
        positions = positions[usable]
        times = times[usable]

        # Group each batch by ID. Flights may span multiple batches.
        if len(positions):
            order = np.argsort(positions, kind="stable")
            grouped = positions[order]

            boundaries = np.r_[
                0,
                np.flatnonzero(np.diff(grouped)) + 1,
                len(grouped),
            ]

            for start, stop in zip(
                boundaries[:-1], boundaries[1:]
            ):
                position = grouped[start]
                count = stop - start

                if written[position] + count > expected[position]:
                    raise ValueError(
                        "A flight exceeds its coverage-report row count."
                    )

                destination = offsets[position] + written[position]

                buffer[destination:destination + count] = times[
                    order[start:stop]
                ]
                written[position] += count

        scanned += batch.num_rows

        if batch_number % 50 == 0:
            print(
                f"Scanned {scanned:,} key rows...",
                flush=True,
            )

    if not np.array_equal(recorded, expected):
        raise ValueError(
            "Source row counts differ from the coverage report."
        )

    if not np.array_equal(
        recorded, written + missing + negative
    ):
        raise ValueError(
            "Valid, missing, and negative key counts do not reconcile."
        )

    results = []

    for position, flight_id in enumerate(header.index):
        start = offsets[position]
        times = buffer[start:start + written[position]]

        steps, occurrences = np.unique(
            times, return_counts=True
        )

        differences = np.diff(steps)
        gaps = differences[differences > 1]

        duplicate_groups = int(
            np.count_nonzero(occurrences > 1)
        )
        duplicate_extras = int((occurrences - 1).sum())

        results.append({
            "flight_id": int(flight_id),
            "recorded_rows": int(recorded[position]),
            "missing_timestep_rows": int(missing[position]),
            "negative_timestep_rows": int(negative[position]),
            "valid_timestep_rows": int(written[position]),
            "distinct_valid_timesteps": len(steps),
            "duplicate_timestep_key_groups": duplicate_groups,
            "duplicate_timestep_extra_rows": duplicate_extras,
            "first_valid_timestep": (
                int(steps[0]) if len(steps) else None
            ),
            "last_valid_timestep": (
                int(steps[-1]) if len(steps) else None
            ),
            "gap_events": len(gaps),
            "missing_index_positions": int((gaps - 1).sum()),
            "needs_key_review": bool(
                recorded[position] == 0
                or missing[position] > 0
                or negative[position] > 0
                or duplicate_groups > 0
            ),
            "needs_sequence_review": bool(len(gaps) > 0),
        })

    return pd.DataFrame(results), scanned


def main():
    output = ROOT / "reports/full_timestep_audit.csv"

    if output.exists():
        raise FileExistsError(
            "Audit already exists; review before rerunning."
        )

    header = pd.read_csv(
        ROOT / "data/raw/all_flights/flight_header.csv",
        index_col="Master Index",
    )

    # Each sensor repeats the same recorded-row count for a flight.
    # Retrieve it from one sensor to avoid multiplying row totals.
    coverage = pd.read_csv(
        ROOT / "reports/full_coverage_by_sensor.csv",
        usecols=["flight_id", "sensor", "recorded_rows"],
    )

    counts = coverage.loc[
        coverage["sensor"].eq("E1 OilP"),
        ["flight_id", "recorded_rows"],
    ].set_index("flight_id")

    if (
        not counts.index.is_unique
        or set(counts.index) != set(header.index)
    ):
        raise ValueError("Coverage and header IDs do not match.")

    expected = (
        counts["recorded_rows"]
        .reindex(header.index)
        .to_numpy()
    )

    dataset = ds.dataset(
        ROOT / "data/raw/all_flights/one_parq",
        format="parquet",
    )

    source_rows = dataset.count_rows()

    if int(expected.sum()) != source_rows:
        raise ValueError(
            "Coverage total differs from the source dataset."
        )

    print(
        f"Auditing {source_rows:,} source keys.",
        flush=True,
    )
    print(
        f"Timestep array: approximately "
        f"{source_rows * 8 / 1024**2:,.1f} MiB "
        "plus reading and report overhead.",
        flush=True,
    )

    started = perf_counter()
    report, scanned = audit_keys(dataset, header, expected)

    if scanned != source_rows:
        raise ValueError(
            "Scan does not match the source row count."
        )

    metadata = (
        header[["before_after", "label"]]
        .rename(columns={"label": "maintenance_label"})
        .rename_axis("flight_id")
        .reset_index()
    )

    report = report.merge(
        metadata,
        on="flight_id",
        how="left",
        validate="one_to_one",
    )

    for column in [
        "first_valid_timestep",
        "last_valid_timestep",
    ]:
        report[column] = report[column].astype("Int64")

    report.to_csv(output, index=False, mode="x")

    print("\nFull-source key/timestep audit completed.")
    print("Source rows:", f"{scanned:,}")
    print(
        "Flight-association audit records:",
        f"{len(report):,}",
    )

    for column in [
        "missing_timestep_rows",
        "negative_timestep_rows",
        "duplicate_timestep_key_groups",
        "duplicate_timestep_extra_rows",
        "gap_events",
        "missing_index_positions",
        "needs_key_review",
        "needs_sequence_review",
    ]:
        print(f"{column}: {int(report[column].sum()):,}")

    print(f"Elapsed seconds: {perf_counter() - started:.1f}")
    print("Saved:", output)
    print("No source readings were changed or removed.")
    print(
        "Repeated keys are not yet classified "
        "as identical or conflicting."
    )
    print(
        "Duplicate physical flights across different IDs "
        "remain a separate check."
    )


if __name__ == "__main__":
    main()