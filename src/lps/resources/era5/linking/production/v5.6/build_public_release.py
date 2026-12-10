#!/usr/bin/env python3
"""Build the two-file public v5.6 all-season catalogue after final QA."""

from __future__ import annotations

import importlib.util
from pathlib import Path


HERE = Path(__file__).resolve().parent
V55_SCRIPT = HERE.parent / "v5.5" / "build_public_release.py"
spec = importlib.util.spec_from_file_location("v55_public_release", V55_SCRIPT)
if spec is None or spec.loader is None:
    raise ImportError(V55_SCRIPT)
release = importlib.util.module_from_spec(spec)
spec.loader.exec_module(release)

release.DEFAULT_SOURCE = (
    HERE.parents[1]
    / "tracks/lps_v5.6-era5-1940-2025-core-release-candidate.parquet"
)
release.DEFAULT_QA = HERE / "final_qa/final_release_qa.json"
release.DEFAULT_OUTPUT_DIR = HERE / "public-release"
release.STEM = "lps_v5.6-era5-1940-2025-core"
release.PUBLIC_COLUMNS = tuple(
    name for name in release.PUBLIC_COLUMNS if name != "closed_isobars_2hpa_local"
)
pressure_index = release.PUBLIC_COLUMNS.index("pressure_deficit_hpa") + 1
release.PUBLIC_COLUMNS = (
    release.PUBLIC_COLUMNS[:pressure_index]
    + ("closed_isobars_2hpa_actual",)
    + release.PUBLIC_COLUMNS[pressure_index:]
    + ("intensity_basis", "event_peak_intensity_basis")
)


if __name__ == "__main__":
    release.main()
