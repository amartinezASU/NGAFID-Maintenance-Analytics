from pathlib import Path

import pandas as pd
import dask.dataframe as dd
from dask.diagnostics import ProgressBar


# Find the project folder independently of the terminal location.
project_root = Path(__file__).resolve().parents[1]

source = project_root / "data" / "raw" / "all_flights"
output = project_root / "data" / "derived" / "flights"

pilot_path = project_root / "docs" / "pilot_flight_ids.csv"
manifest_path = project_root / "reports" / "pilot_extraction_manifest.csv"


# Read the flight metadata.
header = pd.read_csv(
    source / "flight_header.csv",
    index_col="Master Index",
)

if not header.index.is_unique:
    raise ValueError("Header index is not unique. Investigate before extracting.")

if len(header) < 20:
    raise ValueError("Fewer than 20 header records are available.")


# Select a deterministic plumbing pilot, not a representative sample.
pilot = header.sort_index().head(20)
pilot_ids = pilot.index.tolist()


# Prevent accidental replacement of an earlier pilot run.
# Do not overwrite an already completed extraction.
if manifest_path.exists():
    raise FileExistsError(
        "An extraction manifest already exists. Review it before rerunning."
    )

# Reuse an existing pilot list only if it matches this selection.
if pilot_path.exists():
    saved_pilot = pd.read_csv(
        pilot_path,
        index_col="Master Index",
    )

    pd.testing.assert_frame_equal(
        saved_pilot,
        pilot[["before_after", "label"]],
    )

    print("Existing pilot list verified; reusing it.")

if output.exists() and any(output.glob("*.parquet")):
    raise FileExistsError(
        "The flight output folder already contains Parquet files."
    )


# Create output folders and save the chosen IDs.
output.mkdir(parents=True, exist_ok=True)
pilot_path.parent.mkdir(parents=True, exist_ok=True)
manifest_path.parent.mkdir(parents=True, exist_ok=True)

if not pilot_path.exists():
    pilot[["before_after", "label"]].to_csv(pilot_path)

print("Selected header IDs:", pilot_ids)
print("Pilot list saved to:", pilot_path)
print("\nReading all sensor rows for the selected IDs...")


# Filter before computing: do not load the entire source into pandas.
sensor_data = dd.read_parquet(source / "one_parq")
selected = sensor_data.map_partitions(
    lambda partition: partition.loc[
        partition.index.isin(pilot_ids)
    ],
    meta=sensor_data._meta,
)

# One partition at a time limits concurrent memory use.
with ProgressBar():
    batch = selected.compute(scheduler="single-threaded")


# Confirm that every selected ID has sensor rows.
found_ids = set(batch.index.unique())
missing_ids = set(pilot_ids) - found_ids

if missing_ids:
    raise ValueError(f"No sensor rows found for IDs: {sorted(missing_ids)}")


# Save and verify one complete flight association at a time.
manifest = []

for flight_id in pilot_ids:
    flight = batch.loc[batch.index == flight_id].copy()

    # Stable sorting preserves the relative order of equal timesteps.
    flight = flight.sort_values("timestep", kind="stable")

    destination = output / f"{flight_id}.parquet"
    flight.to_parquet(destination, index=True)

    # Verify values, missing values, columns, index, and dtypes.
    saved = pd.read_parquet(destination)
    pd.testing.assert_frame_equal(flight, saved)

    manifest.append(
        {
            "Master Index": flight_id,
            "source_rows": len(flight),
            "saved_rows": len(saved),
            "excluded_rows": 0,
            "first_timestep": flight["timestep"].min(),
            "last_timestep": flight["timestep"].max(),
            "output_file": destination.relative_to(project_root).as_posix(),
        }
    )

    print(f"Verified ID {flight_id}: {len(saved):,} rows")


# Record extraction totals.
manifest = pd.DataFrame(manifest)

assert len(manifest) == 20
assert manifest["source_rows"].sum() == len(batch)
assert manifest["saved_rows"].sum() == len(batch)

manifest.to_csv(manifest_path, index=False)

print("\nPilot extraction completed.")
print("Flight files:", len(manifest))
print("Selected source rows:", f"{len(batch):,}")
print("Saved rows:", f"{manifest['saved_rows'].sum():,}")
print("Excluded rows:", manifest["excluded_rows"].sum())
print("Manifest saved to:", manifest_path)