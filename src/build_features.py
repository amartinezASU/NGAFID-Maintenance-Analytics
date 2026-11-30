from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.dataset as ds

ROOT = Path(__file__).resolve().parents[1]
COVERAGE_THRESHOLD = 0.90
STATISTICS = ["mean", "std", "min", "max"]

def build_features():
    manifest = pd.read_csv(ROOT / "reports/pilot_extraction_manifest.csv")
    quality = pd.read_csv(ROOT / "reports/quality_by_sensor.csv")
    quality = quality.set_index(["Master Index", "sensor"])
    types = pd.read_csv(ROOT / "reports/inspection/sensor_types.csv", index_col=0)

    # This inspection report identifies the 23 sensors of interest
    # Excludes timestep and cluster columns, which are not sensor measurements.
    sensors = types.index[types["data_type"] == "float64"].tolist()

    if len(sensors) != 23 or not quality.index.is_unique:
        raise ValueError("Review sensor schema or quality-report keys.")

    if manifest["Master Index"].duplicated().any():
        raise ValueError("Duplicate IDs in extraction manifest.")

    feature_rows = []
    eligible_flights = []

    for _, item in manifest.iterrows():
        flight_id = int(item["Master Index"])
        flight = pd.read_parquet(ROOT / item["output_file"])
        n_total = len(flight)

        if not n_total or not (flight.index == flight_id).all():
            raise ValueError(
                f"Empty file or mismatched ID: {flight_id}"
            )
        
        if n_total != int(item["source_rows"]):
            raise ValueError(
                f"Source row count mismatch for ID {flight_id}: "
                f"{n_total} != {item['source_rows']}"
            )

        if flight.reset_index().duplicated(["Master Index", "timestep"]).any():
            raise ValueError(
                f"Duplicate timesteps for ID {flight_id}"
            )

        for sensor in sensors:
            readings = flight[sensor]

            # Existing finite readings for calculating statistics
            finite = readings.loc[np.isfinite(readings.to_numpy(dtype="float64"))]
            n_observed = len(finite)
            coverage = n_observed / n_total
            previous = quality.loc[(flight_id, sensor)]

            if (
                n_total != int(previous["recorded_rows"])
                or n_observed != int(previous["finite_values"])
            ):
                raise ValueError(
                    f"Quality report mismatch: {flight_id}, {sensor}"
                )

            values = {stat: np.nan for stat in STATISTICS}

            if n_observed > 0:
                values.update(
                    mean=finite.mean(),
                    min=finite.min(),
                    max=finite.max(),
                )

            if n_observed > 1:
                values["std"] = finite.std(ddof=1)

            for stat in STATISTICS:
                name = f"{sensor}__{stat}"
                value = values[stat]
                eligible = (coverage >= COVERAGE_THRESHOLD and np.isfinite(value))

                feature_rows.append({
                    "flight_id": flight_id,
                    "feature": name,
                    "value": value,
                    "n_observed": n_observed,
                    "n_total": n_total,
                })

                eligible_flights.append({
                    "flight_id": flight_id,
                    "feature": name,
                    "finite_coverage_pct": round(100 * coverage, 4),
                    "eligible_for_analysis": bool(eligible),})

        print(f"Summarized ID {flight_id}: "
              f"{n_total:,} recorded rows")

    features = pd.DataFrame(feature_rows)
    eligibility = pd.DataFrame(eligible_flights)

    expected = len(manifest) * len(sensors) * len(STATISTICS)

    if len(features) != expected:
        raise ValueError("Unexpected feature-record count.")

    if features.duplicated(["flight_id", "feature"]).any():
        raise ValueError("Duplicate feature keys.")

    # Keep maintenance metadata separate from sensor features for clarity
    header = pd.read_csv(ROOT / "data/raw/all_flights/flight_header.csv", index_col="Master Index",)
    meta = header.loc[manifest["Master Index"].tolist()].reset_index()

    meta = meta.rename(columns={
        "Master Index": "flight_id",
        "label": "maintenance_label",})

    # This column order matches the guide's PostgreSQL metadata table.
    meta = meta[[
        "flight_id",
        "before_after",
        "date_diff",
        "flight_length",
        "maintenance_label",
    ]]

    # Independent validation:
    # Read oil temp from original source
    # for the first selected association
    check_id = int(manifest.iloc[0]["Master Index"])
    check_sensor = "E1 OilT"

    source = ds.dataset(ROOT / "data/raw/all_flights/one_parq", format="parquet")

    raw = source.to_table(
        columns=[check_sensor],
        filter=(ds.field("Master Index") == check_id),
        use_threads=False,)

    raw_values = raw[check_sensor].to_numpy()
    raw_finite = raw_values[np.isfinite(raw_values)]

    reference = {
        "n_total": len(raw_values),
        "n_observed": len(raw_finite),
        "mean": (float(raw_finite.mean()) if len(raw_finite) else np.nan),
        "std": (float(raw_finite.std(ddof=1)) if len(raw_finite) > 1 else np.nan),
        "min": (float(raw_finite.min()) if len(raw_finite) else np.nan),
        "max": (float(raw_finite.max()) if len(raw_finite) else np.nan),
    }    

    calculated = features.loc[
        features["flight_id"].eq(check_id)
        & features["feature"].str.startswith(check_sensor + "__")
    ].set_index("feature")

    checks = []

    for name, source_value in reference.items():
        if name in STATISTICS:
            feature_value = calculated.loc[
                f"{check_sensor}__{name}", "value"
            ]
        else:
            feature_value = calculated.iloc[0][name]

        checks.append({
            "flight_id": check_id,
            "sensor": check_sensor,
            "check": name,
            "feature_value": feature_value,
            "source_value": source_value,
            "passed": bool(np.isclose(
                feature_value,
                source_value,
                rtol=1e-10,
                atol=1e-10,
                equal_nan=True,
            )),
        })

    validation = pd.DataFrame(checks)

    if not validation["passed"].all():
        raise ValueError(
            "Independent source validation failed."
        )

    return features, meta, eligibility, validation


def main():
    paths = [
        ROOT / "data/derived/features_long.csv",
        ROOT / "data/derived/flight_meta.csv",
        ROOT / "reports/feature_quality.csv",
        ROOT / "reports/feature_validation.csv",
    ]

    if any(path.exists() for path in paths):
        raise FileExistsError(
            "Feature outputs already exist; review before rerunning."
        )

    tables = build_features()

    for table, path in zip(tables, paths):
        table.to_csv(path, index=False)

    features, meta, eligibility, validation = tables

    print("\nPilot feature build completed.")
    print("Flight associations:", len(meta))
    print("Feature records:", len(features))
    print(
        "Undefined feature values:",
        int(features["value"].isna().sum()),)
    print(
        "Eligible feature records:",
        int(eligibility["eligible_for_analysis"].sum()),)
    print(
        "Independent validation checks passed:",
        int(validation["passed"].sum()),
        "of",
        len(validation),)
    print("Scope: saved 20-record pilot; not the full dataset.")
    print("No raw readings were changed or filled.")


if __name__ == "__main__":
    main()

