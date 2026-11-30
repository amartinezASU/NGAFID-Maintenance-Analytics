from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

# Analyst policy—not an aircraft safety or maintenance limit.
COVERAGE_THRESHOLD = 0.90

SENSORS = [
    "volt1", "volt2", "amp1", "amp2", "FQtyL", "FQtyR",
    "E1 FFlow", "E1 OilT", "E1 OilP", "E1 RPM",
    "E1 CHT1", "E1 CHT2", "E1 CHT3", "E1 CHT4",
    "E1 EGT1", "E1 EGT2", "E1 EGT3", "E1 EGT4",
    "OAT", "IAS", "VSpd", "NormAc", "AltMSL",
]


def sequence_stats(timesteps):
    # Gaps are integer index positions—not confirmed elapsed seconds.
    unique_steps = np.sort(timesteps.dropna().unique())
    differences = np.diff(unique_steps)
    gaps = differences[differences > 1]

    return {
        "distinct_timesteps": len(unique_steps),
        "duplicate_timestep_extras": int(
            timesteps.notna().sum() - len(unique_steps)
        ),
        "gap_events": len(gaps),
        "missing_index_positions": int((gaps - 1).sum()),
    }


def build_reports():
    manifest = pd.read_csv(
        ROOT / "reports/pilot_extraction_manifest.csv"
    )

    if manifest["Master Index"].duplicated().any():
        raise ValueError("Duplicate flight IDs in extraction manifest.")

    flight_rows = []
    sensor_rows = []
    key_flags = []

    keys = ["Master Index", "timestep"]

    for _, item in manifest.iterrows():
        flight_id = int(item["Master Index"])
        flight = pd.read_parquet(ROOT / item["output_file"])
        n = len(flight)

        if not n or not (flight.index == flight_id).all():
            raise ValueError(
                f"Empty file or mismatched ID: {flight_id}"
            )

        if n != int(item["saved_rows"]) or n != int(item["source_rows"]):
            raise ValueError(
                f"Extraction row-count mismatch: {flight_id}"
            )

        if not pd.api.types.is_integer_dtype(flight["timestep"].dtype):
            raise ValueError(
                f"Timestep dtype needs review: {flight_id}"
            )

        records = flight.reset_index()

        # All records sharing a repeated flight/timestep key.
        duplicate_mask = records.duplicated(keys, keep=False)

        # Identical full records beyond the first occurrence.
        exact_extras = int(
            records.duplicated(keep="first").sum()
        )

        # Find different sensor readings at the same key.
        # These temporary calculations do not remove saved observations.
        vectors = records.drop_duplicates(
            subset=keys + SENSORS
        )
        counts = vectors.groupby(keys, dropna=False).size()
        conflicts = counts[counts > 1].reset_index()[keys]

        duplicate_keys = (
            records.loc[duplicate_mask, keys].drop_duplicates()
        )

        for rule_id, flagged_keys in [
            ("Q01_DUPLICATE_KEY", duplicate_keys),
            ("Q02_SENSOR_CONFLICT", conflicts),
        ]:
            for _, key in flagged_keys.iterrows():
                key_flags.append({
                    "Master Index": flight_id,
                    "timestep": key["timestep"],
                    "rule_id": rule_id,
                    "action": "review_only",
                })

        low_coverage = 0

        for sensor in SENSORS:
            values = flight[sensor].to_numpy(dtype="float64")

            missing = int(np.isnan(values).sum())
            infinite = int(np.isinf(values).sum())

            finite_mask = np.isfinite(values)
            finite = int(finite_mask.sum())
            coverage = finite / n

            if finite + missing + infinite != n:
                raise ValueError("Sensor counts do not reconcile.")

            finite_sequence = sequence_stats(
                flight.loc[finite_mask, "timestep"]
            )

            low_coverage += int(
                coverage < COVERAGE_THRESHOLD
            )

            sensor_rows.append({
                "Master Index": flight_id,
                "sensor": sensor,
                "recorded_rows": n,
                "present_values": n - missing,
                "missing_values": missing,
                "infinite_values": infinite,
                "nonfinite_values": missing + infinite,
                "finite_values": finite,
                "finite_coverage_pct": round(100 * coverage, 4),
                "meets_90pct_coverage": (
                    coverage >= COVERAGE_THRESHOLD
                ),
                **{
                    f"finite_{name}": value
                    for name, value in finite_sequence.items()
                },
            })

        flight_rows.append({
            "Master Index": flight_id,
            "source_rows": int(item["source_rows"]),
            "retained_rows": n,
            "excluded_rows": 0,
            "missing_timestep_rows": int(
                flight["timestep"].isna().sum()
            ),
            "timesteps_sorted": (
                flight["timestep"].dropna().is_monotonic_increasing
            ),
            **sequence_stats(flight["timestep"]),
            "exact_duplicate_extra_rows": exact_extras,
            "conflicting_sensor_key_groups": len(conflicts),
            "sensors_below_90pct": low_coverage,
        })

        print(f"Checked ID {flight_id}: {n:,} rows")

    by_flight = pd.DataFrame(flight_rows)
    by_sensor = pd.DataFrame(sensor_rows)

    flags = pd.DataFrame(
        key_flags,
        columns=[
            "Master Index", "timestep", "rule_id", "action"
        ],
    )

    if len(by_sensor) != len(by_flight) * len(SENSORS):
        raise ValueError(
            "Unexpected number of sensor-quality records."
        )

    if not (
        by_flight["source_rows"]
        == by_flight["retained_rows"] + by_flight["excluded_rows"]
    ).all():
        raise ValueError(
            "Source/retained/excluded totals do not reconcile."
        )

    return by_flight, by_sensor, flags


def main():
    paths = [
        ROOT / "reports/quality_by_flight.csv",
        ROOT / "reports/quality_by_sensor.csv",
        ROOT / "reports/quality_key_flags.csv",
    ]

    if any(path.exists() for path in paths):
        raise FileExistsError(
            "Quality reports already exist; review before rerunning."
        )

    by_flight, by_sensor, flags = build_reports()

    for table, path in zip(
        [by_flight, by_sensor, flags], paths
    ):
        table.to_csv(path, index=False)

    print("\nQuality review completed.")
    print("Flight-quality records:", len(by_flight))
    print("Flight/sensor-quality records:", len(by_sensor))
    print("Key-rule flags:", len(flags))
    print(
        "Retained rows:",
        f"{by_flight['retained_rows'].sum():,}",
    )
    print("Excluded rows:", by_flight["excluded_rows"].sum())
    print(
        "Sensor checks below 90%:",
        int((~by_sensor["meets_90pct_coverage"]).sum()),
    )
    print("No extracted readings were changed or removed.")


if __name__ == "__main__":
    main()