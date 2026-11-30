from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

header = pd.read_csv(
    ROOT / "data/raw/all_flights/flight_header.csv",
    index_col="Master Index",
)

if not header.index.is_unique or header.index.hasnans:
    raise ValueError("Review missing or duplicate Master Index values.")

print("Full-source flight associations:", len(header))
print("Maintenance categories:", header["label"].nunique())

print("\nMaintenance-timing counts:")
print(header["before_after"].value_counts(dropna=False))

print("\nMissing classification fields:")
print(header[["label", "before_after"]].isna().sum())

counts = pd.crosstab(
    header["label"],
    header["before_after"],
).reindex(
    columns=["before", "after", "same"],
    fill_value=0,
)

counts.index.name = "maintenance_label"

print("\nCandidate counts by maintenance category:")
print(
    counts.sort_values(
        ["before", "after"],
        ascending=True,
    ).to_string()
)