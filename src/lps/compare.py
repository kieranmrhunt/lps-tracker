"""Compare two scientific tables by identity, with explicit numerical tolerance."""
from pathlib import Path

import numpy as np
import pandas as pd

from .records import clean


def _frame(source, keys, columns):
    if isinstance(source, pd.DataFrame):
        data = source
    else:
        path = Path(source)
        use = list(dict.fromkeys(keys + columns)) if columns else None
        if path.suffix == ".parquet":
            data = pd.read_parquet(path, columns=use)
        else:
            data = pd.read_csv(path, usecols=use, float_precision="round_trip", low_memory=False)
    if missing := set(keys + columns) - set(data.columns):
        raise ValueError(f"Missing columns {sorted(missing)}")
    if data[keys].isna().any().any() or data.duplicated(keys).any():
        raise ValueError(f"Expected a unique, complete key {keys}")
    return data.set_index(keys).sort_index()


def compare(expected, actual, *, keys, columns=None, atol=0.0):
    """Check row keys, missingness and values. Only floating-point values use atol."""
    if isinstance(keys, str) or isinstance(columns, str):
        raise ValueError("Supply a list of key names and optionally a list of value columns")
    keys, columns = list(keys), list(columns or [])
    if not keys or len(keys) != len(set(keys)) or set(keys) & set(columns):
        raise ValueError("Specify distinct keys separate from the value columns")
    if not np.isfinite(atol) or atol < 0:
        raise ValueError("atol must be finite and non-negative")
    left, right = (_frame(table, keys, columns) for table in (expected, actual))
    missing = left.index.difference(right.index)
    unexpected = right.index.difference(left.index)
    shared = left.index.intersection(right.index)
    left, right = left.loc[shared], right.loc[shared]
    only_left = left.columns.difference(right.columns).tolist()
    only_right = right.columns.difference(left.columns).tolist()
    differences = {}
    maximum = {}
    for column in (columns or left.columns.intersection(right.columns)):
        a, b = left[column], right[column]
        common_null = a.isna() & b.isna()
        numeric = all(pd.api.types.is_numeric_dtype(x) and not pd.api.types.is_bool_dtype(x) for x in (a, b))
        if numeric and any(pd.api.types.is_float_dtype(x) for x in (a, b)):
            x, y = (z.to_numpy(dtype=float, na_value=np.nan) for z in (a, b))
            different = ~np.isclose(x, y, atol=atol, rtol=0., equal_nan=True)
            finite = np.isfinite(x) & np.isfinite(y)
            maximum[column] = float(np.max(np.abs(x[finite] - y[finite]), initial=0.))
        else:
            different = ~(common_null | a.eq(b).fillna(False)).to_numpy(dtype=bool)
        if different.any():
            i = int(np.flatnonzero(different)[0])
            differences[column] = {"count": int(different.sum()), "first_key": shared[i],
                                   "expected": a.iloc[i], "actual": b.iloc[i]}
    return clean({"equal": not (len(missing) or len(unexpected) or only_left or only_right or differences),
                  "keys": keys, "atol": atol, "common_rows": len(shared),
                  "missing_rows": len(missing), "unexpected_rows": len(unexpected),
                  "first_missing_key": missing[0] if len(missing) else None,
                  "first_unexpected_key": unexpected[0] if len(unexpected) else None,
                  "missing_columns": only_left, "unexpected_columns": only_right,
                  "differences": differences, "max_absolute_error": maximum})
