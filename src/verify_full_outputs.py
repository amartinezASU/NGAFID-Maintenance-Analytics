from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "data/derived/full_features"


def check(name, condition):
    if not bool(condition):
        raise ValueError(f"FAILED: {name}")
    print(f"PASS: {name}")


def main():
    print("Reading saved feature outputs...", flush=True)

    metadata = pd.read_csv(FOLDER / "flight_meta.csv")
    features = pd.read_csv(FOLDER / "features_long.csv")
    quality = pd.read_csv(FOLDER / "feature_quality.csv")
    validation = pd.read_csv(FOLDER / "pilot_validation.csv")

    keys = ["flight_id", "feature"]

    check("28,935 metadata records", len(metadata) == 28_935)
    check("Unique metadata IDs", metadata["flight_id"].is_unique)
    check("No missing metadata IDs", metadata["flight_id"].notna().all())

    check("2,662,020 feature records", len(features) == 2_662_020)
    check("2,662,020 quality records", len(quality) == 2_662_020)
    check("No missing feature keys", features[keys].notna().all().all())
    check("Unique feature keys", not features.duplicated(keys).any())
    check("Unique quality keys", not quality.duplicated(keys).any())

    # The builder writes these files in matching key order.
    check(
        "Feature and quality keys align",
        features[keys].equals(quality[keys]),
    )

    check(
        "All features reference valid metadata",
        features["flight_id"].isin(metadata["flight_id"]).all(),
    )

    types = pd.read_csv(
        ROOT / "reports/inspection/sensor_types.csv",
        index_col=0,
    )
    sensors = types.index[
        types["data_type"].eq("float64")
    ].tolist()

    expected_names = {
        f"{sensor}__{stat}"
        for sensor in sensors
        for stat in ["mean", "std", "min", "max"]
    }

    check(
        "Expected 92 feature names",
        len(expected_names) == 92
        and set(features["feature"]) == expected_names,
    )

    check(
        "92 feature records per flight association",
        features.groupby("flight_id").size().eq(92).all(),
    )

    check("Positive recorded-row counts", features["n_total"].gt(0).all())
    check(
        "Observed counts are within recorded counts",
        (
            features["n_observed"].ge(0)
            & features["n_observed"].le(features["n_total"])
        ).all(),
    )

    values = features["value"].to_numpy(dtype="float64")
    check("No infinite feature values", not np.isinf(values).any())
    check("53,715 undefined values", features["value"].isna().sum() == 53_715)

    coverage = features["n_observed"] / features["n_total"]
    expected_eligibility = (
        coverage.ge(0.90).to_numpy()
        & np.isfinite(values)
    )

    check(
        "No missing eligibility flags",
        quality["eligible_for_analysis"].notna().all(),
    )
    check(
        "Eligibility flags match coverage and defined values",
        np.array_equal(
            quality["eligible_for_analysis"].to_numpy(),
            expected_eligibility,
        ),
    )
    check(
        "Saved coverage percentages match the counts",
        np.allclose(
            quality["finite_coverage_pct"].to_numpy(),
            np.round(100 * coverage.to_numpy(), 4),
            rtol=0,
            atol=1e-8,
        ),
    )

    check(
        "2,571,272 eligible feature records",
        quality["eligible_for_analysis"].eq(True).sum() == 2_571_272,
    )
    check(
        "90,748 ineligible feature records",
        quality["eligible_for_analysis"].eq(False).sum() == 90_748,
    )

    check("1,840 saved pilot checks", len(validation) == 1_840)
    check(
        "All saved pilot checks passed",
        validation["passed"].notna().all()
        and validation["passed"].eq(True).all(),
    )

    print("\nMaintenance-timing counts:")
    print(metadata["before_after"].value_counts(dropna=False))

    print("\nSaved-output verification completed.")
    print("No files, source readings, or database records were changed.")


if __name__ == "__main__":
    main()