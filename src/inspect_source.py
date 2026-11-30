from pathlib import Path

import pandas as pd
import dask.dataframe as dd


# Find the project folder from this script's location.
project_root = Path(__file__).resolve().parents[1]

base = project_root / "data" / "raw" / "all_flights"
out = project_root / "reports" / "inspection"

# Create the inspection output folder if needed.
out.mkdir(parents=True, exist_ok=True)

# Read the smaller flight metadata table.
h = pd.read_csv(
    base / "flight_header.csv",
    index_col="Master Index",
)

# Set up access to the larger sensor dataset.
# This does not load all sensor measurements into memory.
d = dd.read_parquet(base / "one_parq")

# Display the dataset structure.
print("Header shape:", h.shape)
print("Header unique index:", h.index.is_unique)
print("Header columns:", h.columns.tolist())
print("Sensor index name:", d.index.name)
print("Sensor columns:", d.columns.tolist())
print("Sensor partitions:", d.npartitions)

print("\nBefore/after values and counts:")
print(h["before_after"].value_counts(dropna=False))

# Save small inspection reports.
h.head(25).to_csv(out / "header_preview.csv")

h.isna().mean().rename("missing_fraction").to_csv(
    out / "header_missing.csv"
)

h["before_after"].value_counts(dropna=False).to_csv(
    out / "label_counts.csv"
)

# Additional outputs to help document data types.
h.dtypes.astype(str).rename("data_type").to_csv(
    out / "header_types.csv"
)

d.dtypes.astype(str).rename("data_type").to_csv(
    out / "sensor_types.csv"
)

print("\nInspection reports saved to:", out.resolve())