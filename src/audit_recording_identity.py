"""Read-only, cross-ID screen for identical complete sensor recordings.

Timestep and all sensor values define a recording. ID, timing and maintenance
annotations do not. Hash matches are candidates, not proof: candidates receive
an exact sorted-array comparison. Partial overlaps and related aircraft/events
are outside this audit. Missing values stay missing; signed zeros compare equal.
"""

import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds

ROOT = Path(__file__).resolve().parents[1]
BATCH_SIZE = 65_536
MAX_VERIFY_ROWS = 1_000_000
ID = "Master Index"


def canonical_frame(batch, sensors):
    frame = batch.to_pandas(ignore_metadata=True)
    if frame[ID].isna().any() or not pd.api.types.is_integer_dtype(frame[ID]):
        raise ValueError("Source IDs must be present integers.")
    if frame["timestep"].isna().any() or not pd.api.types.is_integer_dtype(
        frame["timestep"]
    ):
        raise ValueError("Timesteps must be present integers.")
    if (frame["timestep"] < 0).any():
        raise ValueError("Negative timesteps require review.")
    # Copy only in memory. Normalize float encodings, never source values.
    values = frame[sensors].to_numpy(dtype=np.float64, copy=True)
    if np.isinf(values).any():
        raise ValueError("Infinite source readings require review.")
    values[np.isnan(values)] = np.nan
    values[values == 0] = 0.0
    readings = pd.DataFrame(values, columns=sensors)
    readings.insert(0, "timestep", frame["timestep"].to_numpy())
    return frame[ID].to_numpy(), readings


def fingerprints(dataset, ids, sensors, batch_size=BATCH_SIZE, progress=True):
    ids = pd.Index(ids, name=ID)
    if ids.hasnans or not ids.is_unique:
        raise ValueError("Expected IDs must be present and unique.")
    n = len(ids)
    counts = np.zeros(n, dtype=np.int64)
    sums = np.zeros(n, dtype=np.uint64)
    xors = np.zeros(n, dtype=np.uint64)
    scanned = 0
    scanner = dataset.scanner(
        columns=[ID, "timestep"] + sensors,
        batch_size=batch_size,
        use_threads=False,
        batch_readahead=1,
        fragment_readahead=1,
    )
    for number, batch in enumerate(scanner.to_batches(), 1):
        if not batch.num_rows:
            continue
        source_ids, readings = canonical_frame(batch, sensors)
        positions = ids.get_indexer(source_ids)
        if (positions < 0).any():
            raise ValueError("Source ID absent from metadata.")
        hashes = pd.util.hash_pandas_object(readings, index=False).to_numpy()
        order = np.argsort(positions, kind="stable")
        grouped = positions[order]
        starts = np.r_[0, np.flatnonzero(np.diff(grouped)) + 1]
        targets = grouped[starts]
        counts[targets] += np.diff(np.r_[starts, len(grouped)])
        # uint64 arithmetic intentionally wraps modulo 2**64. Both operations
        # are independent of row order and Parquet/batch boundaries.
        sums[targets] += np.add.reduceat(hashes[order], starts, dtype=np.uint64)
        xors[targets] ^= np.bitwise_xor.reduceat(hashes[order], starts)
        scanned += batch.num_rows
        if progress and number % 50 == 0:
            print(f"Fingerprinted {scanned:,} source rows...", flush=True)
    if (counts == 0).any():
        raise ValueError("Some metadata IDs have no source readings.")
    report = pd.DataFrame({
        "flight_id": ids.to_numpy(),
        "recorded_rows": counts,
        "row_hash_sum": [f"{int(x):016x}" for x in sums],
        "row_hash_xor": [f"{int(x):016x}" for x in xors],
    })
    return report, scanned


def confirm_candidates(dataset, report, sensors):
    keys = ["recorded_rows", "row_hash_sum", "row_hash_xor"]
    candidates = report[report.duplicated(keys, keep=False)]
    results = []
    exact_group = 0
    for candidate_group, (_, group) in enumerate(
        candidates.groupby(keys, sort=True), 1
    ):
        if int(group.recorded_rows.sum()) > MAX_VERIFY_ROWS:
            raise ValueError(
                "A candidate group exceeds the memory guard. No all-clear; "
                "review this group with a bounded exact-comparison workflow."
            )
        members = group.flight_id.astype(int).tolist()
        table = dataset.to_table(
            columns=[ID, "timestep"] + sensors,
            filter=ds.field(ID).isin(members),
            use_threads=False,
        )
        source_ids, values = canonical_frame(table, sensors)
        classes = []
        for flight_id in members:
            selection = source_ids == flight_id
            sequence = values.loc[selection].sort_values("timestep")
            expected = int(group.loc[group.flight_id == flight_id, "recorded_rows"].iloc[0])
            if len(sequence) != expected or sequence.timestep.duplicated().any():
                raise ValueError("Candidate row counts/keys changed or need review.")
            # Keep int64 timestep separate from float64 sensors: no lossy cast.
            times = sequence.timestep.to_numpy()
            readings = sequence[sensors].to_numpy()
            for equivalence_class in classes:
                reference = equivalence_class[0]
                if np.array_equal(times, reference[1]) and np.array_equal(
                    readings, reference[2], equal_nan=True
                ):
                    equivalence_class.append((flight_id, times, readings))
                    break
            else:
                classes.append([(flight_id, times, readings)])
        for equivalence_class in classes:
            if len(equivalence_class) > 1:
                exact_group += 1
                group_id = exact_group
            else:
                group_id = None
            for flight_id, _, _ in equivalence_class:
                results.append({
                    "candidate_group": candidate_group,
                    "flight_id": flight_id,
                    "exact_duplicate_group": group_id,
                    "exact_group_size": len(equivalence_class),
                    "exact_duplicate_confirmed": len(equivalence_class) > 1,
                })
    columns = [
        "candidate_group", "flight_id", "exact_duplicate_group",
        "exact_group_size", "exact_duplicate_confirmed",
    ]
    return pd.DataFrame(results, columns=columns)


def main():
    destination = ROOT / "reports/recording_identity_audit"
    if destination.exists():
        raise FileExistsError("Audit folder already exists; review before rerunning.")
    header = pd.read_csv(
        ROOT / "data/raw/all_flights/flight_header.csv", index_col=ID
    )
    types = pd.read_csv(ROOT / "reports/inspection/sensor_types.csv", index_col=0)
    sensors = types.index.difference(["timestep", "cluster"], sort=False).tolist()
    if len(sensors) != 23 or not types.loc[sensors, "data_type"].eq("float64").all():
        raise ValueError("Review the expected 23 float64 sensor channels.")
    prior = pd.read_csv(ROOT / "reports/full_timestep_audit.csv")
    if not prior.flight_id.is_unique or set(prior.flight_id) != set(header.index):
        raise ValueError("Metadata and previous key-audit IDs differ.")
    if prior[["needs_key_review", "needs_sequence_review"]].to_numpy().any():
        raise ValueError("Resolve the previous key/timestep audit first.")
    expected = prior.set_index("flight_id").recorded_rows.reindex(header.index)
    dataset = ds.dataset(ROOT / "data/raw/all_flights/one_parq", format="parquet")
    for sensor in sensors:
        if not pa.types.is_float64(dataset.schema.field(sensor).type):
            raise ValueError(f"Unexpected source sensor type: {sensor}")
    source_rows = dataset.count_rows()
    if int(expected.sum()) != source_rows:
        raise ValueError("Source total differs from the previous audit.")
    print(f"Checking {source_rows:,} rows across all {len(sensors)} sensors.", flush=True)
    started = perf_counter()
    report, scanned = fingerprints(dataset, header.index, sensors)
    if scanned != source_rows or not np.array_equal(report.recorded_rows, expected):
        raise ValueError("Per-ID source counts differ from the previous audit.")
    matches = confirm_candidates(dataset, report, sensors)
    metadata = header[["before_after", "label"]].rename(
        columns={"label": "maintenance_label"}
    ).rename_axis("flight_id").reset_index()
    report = report.merge(metadata, on="flight_id", validate="one_to_one")
    matches = matches.merge(metadata, on="flight_id", validate="one_to_one")
    confirmed = matches[matches.exact_duplicate_confirmed.eq(True)]
    summary = {
        "source_rows": scanned,
        "association_count": len(report),
        "sensor_count": len(sensors),
        "maintenance_categories": int(metadata.maintenance_label.nunique()),
        "fingerprint_candidate_associations": len(matches),
        "fingerprint_candidate_groups": int(matches.candidate_group.nunique()),
        "exact_duplicate_associations": len(confirmed),
        "exact_duplicate_groups": int(confirmed.exact_duplicate_group.nunique()),
        "elapsed_seconds": round(perf_counter() - started, 1),
        "pandas_version": pd.__version__,
        "scope": "Complete recordings: identical timestep and all 23 sensor sequences across IDs.",
        "normalization": "In-memory only: missing values compare equal; signed zeros compare equal.",
        "limitations": "Does not rule out partial overlaps, near duplicates, shared aircraft/events, or other dependence.",
        "source_changed": False,
        "sensors": sensors,
    }
    # Create outputs only after the scan and any required exact checks succeed.
    destination.mkdir(parents=False, exist_ok=False)
    report.to_csv(destination / "recording_fingerprints.csv", index=False, mode="x")
    matches.to_csv(destination / "candidate_recording_matches.csv", index=False, mode="x")
    with (destination / "audit_summary.json").open("x", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    print("\nCross-ID complete-recording audit completed.")
    for key, value in summary.items():
        if key not in {"sensors", "pandas_version"}:
            print(f"{key}: {value}")
    print("Saved:", destination)
    print("No source, feature files, or PostgreSQL records were changed.")


if __name__ == "__main__":
    main()
