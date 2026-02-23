"""Compatibility shim for the optional 'lap' dependency.

Ultralytics tracking utilities import `lap` unconditionally and will attempt to auto-install
it if missing. On some macOS setups (e.g., no Xcode Command Line Tools), compiling `lap`
may fail.

This module provides a minimal subset of the `lap` API used by Ultralytics:
- `lapjv(cost_matrix, extend_cost=True, cost_limit=...)`

Implementation uses SciPy's Hungarian solver (`scipy.optimize.linear_sum_assignment`).
It is slower than the native `lap` package but keeps Solutions demos runnable.

If you have a working native `lap` installation, it will take precedence over this shim
because site-packages appear earlier on `sys.path` than QueueFlow's appended `src/`.
"""

from __future__ import annotations

from typing import Any, Tuple

import numpy as np
import scipy.optimize

__version__ = "0.5.12.queueflow-shim"


def lapjv(
    cost_matrix: Any,
    *,
    extend_cost: bool = True,  # kept for signature compatibility
    cost_limit: float | None = None,
) -> Tuple[float, np.ndarray, np.ndarray]:
    """Solve the linear assignment problem.

    Returns:
        (cost, x, y)
        - x: shape (N,), x[i] is assigned column for row i, or -1
        - y: shape (M,), y[j] is assigned row for column j, or -1

    Notes:
    - When `cost_limit` is set, assignments whose cost exceeds the limit are rejected.
    """

    cm = np.asarray(cost_matrix)
    if cm.ndim != 2:
        raise ValueError("cost_matrix must be 2D")

    n, m = cm.shape
    if n == 0 or m == 0:
        return 0.0, np.full((n,), -1, dtype=int), np.full((m,), -1, dtype=int)

    row_ind, col_ind = scipy.optimize.linear_sum_assignment(cm)

    x = np.full((n,), -1, dtype=int)
    y = np.full((m,), -1, dtype=int)

    total_cost = 0.0
    for r, c in zip(row_ind, col_ind, strict=False):
        cst = float(cm[r, c])
        if cost_limit is not None and cst > float(cost_limit):
            continue
        x[int(r)] = int(c)
        y[int(c)] = int(r)
        total_cost += cst

    return total_cost, x, y
