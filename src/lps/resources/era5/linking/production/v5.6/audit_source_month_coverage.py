#!/usr/bin/env python3
"""Audit that the all-season linked source spans every 1940–2025 month."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import polars as pl


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = ROOT / "tracks/lps_v5.5-era5-1940-2025-parallel.csv"
DEFAULT_DETECTOR_MANIFEST = ROOT / "tracks/lps_v5.3.json"
DEFAULT_LINK_MANIFEST = ROOT / "tracks/lps_v5.5-era5-1940-2025-parallel-run-manifest.json"
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "audit/source_month_coverage.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument(
        "--detector-manifest", type=Path, default=DEFAULT_DETECTOR_MANIFEST
    )
    parser.add_argument("--link-manifest", type=Path, default=DEFAULT_LINK_MANIFEST)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)

    detector = json.loads(args.detector_manifest.read_text(encoding="utf-8"))
    linker = json.loads(args.link_manifest.read_text(encoding="utf-8"))
    detector_manifest_sha = sha256(args.detector_manifest)
    source_sha = sha256(args.input)
    detector_files = detector.get("files", [])
    detector_months = [str(item.get("month", "")) for item in detector_files]
    detector_files_present_and_sized = all(
        Path(item["path"]).is_file()
        and Path(item["path"]).stat().st_size == int(item["bytes"])
        and int(item["rows"]) > 0
        for item in detector_files
    )
    detector_manifests_verified = all(
        Path(item["detector_manifest"]).is_file()
        and sha256(Path(item["detector_manifest"]))
        == item["detector_manifest_sha256"]
        for item in detector_files
    )
    link_blocks = linker.get("blocks", [])
    link_block_years = [int(item.get("core_year", -1)) for item in link_blocks]
    link_statuses_verified = all(
        Path(item["status"]).is_file()
        and sha256(Path(item["status"])) == item["status_sha256"]
        for item in link_blocks
    )

    source = (
        pl.scan_csv(args.input, try_parse_dates=False)
        .select(pl.col("time").cast(pl.String))
        .with_columns(
            pl.col("time").str.slice(0, 7).str.replace("-", "").alias("yyyymm")
        )
    )
    clock = (
        source.select(
            pl.len().alias("rows"),
            pl.col("time").min().alias("first_time"),
            pl.col("time").max().alias("last_time"),
        )
        .collect(engine="streaming")
        .row(0, named=True)
    )
    expected = pd.period_range("1940-01", "2025-12", freq="M").strftime("%Y%m").tolist()
    actual = (
        source.select(pl.col("yyyymm").unique().sort())
        .collect(engine="streaming")
        .get_column("yyyymm")
        .to_list()
    )
    missing = sorted(set(expected) - set(actual))
    unexpected = sorted(set(actual) - set(expected))
    checks = {
        "detector_manifest_schema_and_provenance_complete": (
            detector.get("schema") == "lps-v5.3-candidate-collection-v2"
            and detector.get("provenance_complete") is True
        ),
        "detector_manifest_has_exactly_1032_ordered_months": (
            int(detector.get("month_count", -1)) == 1032
            and detector.get("months") == expected
            and detector_months == expected
        ),
        "detector_candidate_files_present_nonempty_and_sized": (
            detector_files_present_and_sized
        ),
        "detector_month_manifests_match_recorded_hashes": detector_manifests_verified,
        "link_manifest_reports_complete": (
            linker.get("schema") == "lps-v5.5-calibrated-production-v1"
            and linker.get("status") == "complete"
        ),
        "link_manifest_uses_exact_detector_collection": (
            linker.get("candidate_collection_sha256") == detector_manifest_sha
        ),
        "link_manifest_catalogue_hash_matches": (
            linker.get("summary", {}).get("catalogue_sha256") == source_sha
        ),
        "link_blocks_cover_every_year_and_status_hashes_match": (
            link_block_years == list(range(1940, 2026))
            and link_statuses_verified
        ),
        "exactly_1032_calendar_months": len(actual) == 1032,
        "no_missing_months": not missing,
        "no_unexpected_months": not unexpected,
        "starts_at_1940_01_01_00utc": str(clock["first_time"]).startswith("1940-01-01 00:00:00"),
        "extends_through_2025_12_31_23utc": str(clock["last_time"]).startswith("2025-12-31 23:00:00"),
    }
    payload = {
        "schema": "lps-v5.6-allseason-source-month-coverage-v2",
        "status": "pass" if all(checks.values()) else "fail",
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "analysis_period": {
            "start": "1940-01-01T00:00:00Z",
            "end": "2025-12-31T23:00:00Z",
            "calendar_months": 1032,
        },
        "checks": checks,
        "statistics": {
            "rows": int(clock["rows"]),
            "first_source_time": str(clock["first_time"]),
            "last_source_time": str(clock["last_time"]),
            "months_present": len(actual),
            "missing_months": missing,
            "unexpected_months": unexpected,
            "detector_candidate_rows": int(detector.get("candidate_rows", 0)),
            "detector_candidate_files": len(detector_files),
            "link_blocks": len(link_blocks),
        },
        "inputs": {
            "linked_catalogue": {
                "path": str(args.input.resolve()),
                "sha256": source_sha,
            },
            "detector_collection_manifest": {
                "path": str(args.detector_manifest.resolve()),
                "sha256": detector_manifest_sha,
            },
            "link_run_manifest": {
                "path": str(args.link_manifest.resolve()),
                "sha256": sha256(args.link_manifest),
            },
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))
    if payload["status"] != "pass":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
