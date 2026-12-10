#!/usr/bin/env python3
"""Build the two-file public v5.5 catalogue after final release QA passes."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path

import pyarrow as pa
import pyarrow.csv as arrow_csv
import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SOURCE = ROOT / "tracks/lps_v5.5-era5-1940-2025-core-release-candidate.parquet"
DEFAULT_QA = Path(__file__).resolve().parent / "final_qa/final_release_qa.json"
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "public-release"
STEM = "lps_v5.5-era5-1940-2025-core"

# The public release is an intentionally small, research-facing projection of
# the reproducible internal table.  An allowlist is safer than trying to keep a
# growing denylist of detector, object-segmentation, association, linker,
# geometry-projection, gap-support and reconciliation implementation fields.
PUBLIC_COLUMNS = (
    # Event identity, valid time and final published centre.
    "track_id",
    "time",
    "year",
    "month",
    "day",
    "hour",
    "lon",
    "lat",
    "life_stage",
    "position_source",
    # Compact position/event support summaries.
    "posterior_gap_hours",
    "posterior_fraction",
    "track_duration_hours",
    "track_observed_support_hours",
    "track_occupancy_fraction",
    # Final-centre circulation and vorticity.
    "max_vort",
    "mean_vort",
    "max_vort_smoothed",
    "mean_vort_850",
    "mean_vort_700",
    "mean_vort_500",
    "mean_vort_deep",
    # Final-centre precipitation and near-surface wind.
    "precip_1hr",
    "precip_24hr",
    "max_wind",
    "mean_wind",
    "p95_anomaly_wind_125km_ms",
    "background_u_300_500km_ms",
    "background_v_300_500km_ms",
    # Final-centre pressure diagnostics.
    "min_mslp",
    "ring_mslp_p60",
    "pressure_deficit_hpa",
    "closed_isobars_2hpa_local",
    # Final-centre humidity and temperature diagnostics.
    "q850_mean_gkg",
    "rh850_mean_pct",
    "t850_mean_k",
    "t850_inner_minus_annulus_k",
    "q700_mean_gkg",
    "rh700_mean_pct",
    "t700_mean_k",
    "t700_inner_minus_annulus_k",
    "q500_mean_gkg",
    "rh500_mean_pct",
    "t500_mean_k",
    "t500_inner_minus_annulus_k",
    "rh_deep_mean_pct",
    "q_deep_mean_gkg",
    "t850_minus_t500_k",
    "t700_minus_t500_k",
    "t_inner_minus_annulus_deep_k",
    # Surface context at the final centre.
    "orography_m",
    "land_fraction",
    # Calibrated instantaneous and event-peak IMD-equivalent intensities.
    "imd_category",
    "imd_label",
    "event_peak_imd_category",
    "event_peak_imd_label",
)

FORBIDDEN_PUBLIC_NAME_PARTS = (
    "association",
    "candidate",
    "object_",
    "detectedcentre",
    "reconciliation",
    "physics_gap",
    "_v54",
    "row_id",
    "source_file",
    "source_row",
    "tracklet",
    "parallel_",
    "geometry_",
    "score_component",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--qa", type=Path, default=DEFAULT_QA)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def temporary_path(destination: Path) -> Path:
    return destination.with_name(f".{destination.name}.tmp-{os.getpid()}")


def refuse_or_prepare(destination: Path, overwrite: bool) -> None:
    if destination.exists() and not overwrite:
        raise FileExistsError(
            f"Refusing to replace existing release file without --overwrite: {destination}"
        )
    destination.parent.mkdir(parents=True, exist_ok=True)


def write_public_parquet(source: Path, destination: Path, overwrite: bool) -> pa.Schema:
    refuse_or_prepare(destination, overwrite)
    source_file = pq.ParquetFile(source)
    columns = list(PUBLIC_COLUMNS)
    missing = sorted(set(columns) - set(source_file.schema_arrow.names))
    if missing:
        raise RuntimeError(f"public allowlist columns missing from source: {missing}")
    forbidden = [
        name
        for name in columns
        if any(part in name.lower() for part in FORBIDDEN_PUBLIC_NAME_PARTS)
    ]
    if forbidden:
        raise AssertionError(f"internal columns survived the public allowlist: {forbidden}")
    if len(columns) >= len(source_file.schema_arrow):
        raise RuntimeError("public allowlist unexpectedly did not reduce the schema")
    schema = pa.schema([source_file.schema_arrow.field(name) for name in columns])
    temporary = temporary_path(destination)
    try:
        with pq.ParquetWriter(
            temporary,
            schema,
            compression="zstd",
            compression_level=6,
            use_dictionary=True,
            write_statistics=True,
        ) as writer:
            for batch in source_file.iter_batches(batch_size=65_536, columns=columns):
                writer.write_batch(batch)
        os.replace(temporary, destination)
    finally:
        if temporary.exists():
            temporary.unlink()
    return schema


def write_csv_gzip(parquet: Path, destination: Path, overwrite: bool) -> None:
    refuse_or_prepare(destination, overwrite)
    temporary = temporary_path(destination)
    parquet_file = pq.ParquetFile(parquet)
    try:
        with temporary.open("wb") as raw:
            with gzip.GzipFile(
                filename="", mode="wb", fileobj=raw, compresslevel=6, mtime=0
            ) as compressed:
                first = True
                for batch in parquet_file.iter_batches(batch_size=4_096):
                    arrow_csv.write_csv(
                        pa.Table.from_batches([batch]),
                        compressed,
                        write_options=arrow_csv.WriteOptions(
                            include_header=first, batch_size=4_096
                        ),
                    )
                    first = False
        os.replace(temporary, destination)
    finally:
        if temporary.exists():
            temporary.unlink()


def main() -> None:
    args = parse_args()
    if not args.source.is_file():
        raise FileNotFoundError(args.source)
    if not args.qa.is_file():
        raise FileNotFoundError(args.qa)
    qa = json.loads(args.qa.read_text(encoding="utf-8"))
    if qa.get("status") != "pass" or not all(qa.get("checks", {}).values()):
        raise RuntimeError("refusing to package a catalogue without passing final QA")
    qa_source = qa.get("inputs", {}).get("final", {}) or qa.get("output", {})
    if Path(qa_source.get("path", "")).resolve() != args.source.resolve():
        raise ValueError("QA record refers to a different source catalogue")
    actual_source_sha = sha256(args.source)
    if qa_source.get("sha256") != actual_source_sha:
        raise ValueError("source catalogue hash differs from the passing QA record")

    parquet_output = args.output_dir / f"{STEM}.parquet"
    csv_output = args.output_dir / f"{STEM}.csv.gz"
    schema = write_public_parquet(args.source, parquet_output, args.overwrite)
    write_csv_gzip(parquet_output, csv_output, args.overwrite)

    public_file = pq.ParquetFile(parquet_output)
    source_file = pq.ParquetFile(args.source)
    checks = {
        "exactly_two_files": sorted(path.name for path in args.output_dir.iterdir())
        == sorted([parquet_output.name, csv_output.name]),
        "row_count_preserved": public_file.metadata.num_rows
        == source_file.metadata.num_rows,
        "schema_matches_allowlist": public_file.schema_arrow.equals(
            schema, check_metadata=False
        ),
        "column_order_matches_allowlist": schema.names == list(PUBLIC_COLUMNS),
        "tracking_implementation_fields_removed": not any(
            part in name.lower()
            for name in schema.names
            for part in FORBIDDEN_PUBLIC_NAME_PARTS
        ),
        "identity_time_position_present": all(
            name in schema.names for name in ("track_id", "time", "lon", "lat")
        ),
        "calibrated_intensity_present": all(
            name in schema.names
            for name in (
                "p95_anomaly_wind_125km_ms",
                "imd_category",
                "imd_label",
                "event_peak_imd_category",
                "event_peak_imd_label",
            )
        ),
    }
    result = {
        "status": "pass" if all(checks.values()) else "fail",
        "checks": checks,
        "source": {
            "path": str(args.source.resolve()),
            "rows": source_file.metadata.num_rows,
            "columns": len(source_file.schema_arrow),
            "sha256": actual_source_sha,
        },
        "public_schema_columns": len(schema),
        "files": [
            {
                "path": str(path.resolve()),
                "bytes": path.stat().st_size,
                "sha256": sha256(path),
            }
            for path in (csv_output, parquet_output)
        ],
    }
    print(json.dumps(result, indent=2))
    if result["status"] != "pass":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
