#!/usr/bin/env python3
"""v5.5 entry point for the frozen liberal parallel linker."""

from __future__ import annotations

import importlib.util
from pathlib import Path


SCRIPT = Path(__file__).resolve()
ROOT = SCRIPT.parents[2]
ENGINE_PATH = ROOT / "production/v5.3.1/parallel_link/run_parallel_link.py"
SPEC = importlib.util.spec_from_file_location("lps_v55_parallel_engine", ENGINE_PATH)
if SPEC is None or SPEC.loader is None:
    raise RuntimeError(f"cannot load reconciliation engine: {ENGINE_PATH}")
ENGINE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(ENGINE)

ENGINE.SCHEMA = "lps-v5.5-calibrated-production-v1"
ENGINE.SCRIPT = SCRIPT
ENGINE.ROOT = ROOT
ENGINE.DEFAULT_PROTOCOL = SCRIPT.with_name("link_protocol.json")
ENGINE.DEFAULT_RUN = SCRIPT.with_name("run")


if __name__ == "__main__":
    ENGINE.main()
