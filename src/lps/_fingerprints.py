"""Canonical comparison of identities, UTC timestamps and centres."""
from __future__ import annotations

import hashlib
import pandas as pd


def positions(frame, keys):
    """Keep multiplicity. Ignore column order, CSV encoding and sub-1e-8° noise."""
    if frame.empty:
        rows = b""
    else:
        x = frame[list(keys) + ["lon", "lat"]].copy()
        for key in ("time", "valid_time"):
            if key in x:
                x[key] = pd.to_datetime(x[key]).dt.strftime("%Y-%m-%dT%H:%M:%S")
        if x.isna().any().any() or x.duplicated(list(keys)).any():
            raise ValueError(f"Missing or duplicate centre keys in {list(keys)} or missing coordinates")
        rows = x.sort_values(list(keys)).to_csv(index=False, header=False, float_format="%.8f",
                                                lineterminator="\n").encode("utf-8")
    return {"rows": len(frame), "sha256": hashlib.sha256(rows).hexdigest()}


CANDIDATE_KEY = ["time", "candidate_uid"]
TRACK_KEY = ["track_id", "valid_time"]
MATCH_KEY = ["source", "track_id", "valid_time"]
