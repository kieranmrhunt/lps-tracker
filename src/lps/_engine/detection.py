"""Transform a scored hourly cube into one ranked candidate table."""
from __future__ import annotations

from typing import Any, Mapping
import numpy as np
import pandas as pd

from .lps53_detect import (
    OUTPUT_COLUMNS, build_candidate_row, candidates_in_domain,
    object_candidates_for_frame, select_diverse_candidates,
)


def candidate_frame(
    arrays: dict[str, np.ndarray],
    score: np.ndarray,
    times: pd.DatetimeIndex,
    parameters: Mapping[str, Any],
    latitudes: np.ndarray,
    longitudes: np.ndarray,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    candidate_id = 0
    for time_index, timestamp in enumerate(times):
        objects = object_candidates_for_frame(
            score[time_index],
            arrays["score_vort_band"][time_index],
            latitudes,
            longitudes,
            parameters,
        )
        domain_objects = candidates_in_domain(objects, parameters)
        selected = select_diverse_candidates(domain_objects, parameters)
        for rank, item in enumerate(selected, start=1):
            rows.append(
                build_candidate_row(
                    item,
                    candidate_id,
                    timestamp.strftime("%Y%m"),
                    timestamp,
                    time_index,
                    arrays,
                    score,
                    latitudes,
                    longitudes,
                    parameters,
                    len(objects),
                    len(domain_objects),
                    len(selected),
                    rank,
                )
            )
            candidate_id += 1
    return pd.DataFrame(rows) if rows else pd.DataFrame(columns=OUTPUT_COLUMNS)
