"""Circle packing: center-only search + exact LP radii.

For fixed centers, maximizing sum of radii subject to pairwise and wall
constraints is a linear program. Solve it exactly (HiGHS) instead of
making a proposer rediscover radii.
"""
import numpy as np
from scipy.optimize import linprog


def lp_radii(centers: np.ndarray) -> tuple[np.ndarray, float]:
    """Optimal radii for fixed centers in the unit square.

    centers: (n, 2) array. Returns (radii, sum_r). Feasible by construction.
    """
    n = len(centers)
    # maximize sum r  <=>  minimize -sum r
    c = -np.ones(n)
    rows, rhs = [], []
    for i in range(n):
        for j in range(i + 1, n):
            row = np.zeros(n)
            row[i] = row[j] = 1.0
            rows.append(row)
            rhs.append(np.linalg.norm(centers[i] - centers[j]))
    bounds = [(0.0, min(x, 1 - x, y, 1 - y)) for x, y in centers]
    res = linprog(c, A_ub=np.array(rows), b_ub=np.array(rhs),
                  bounds=bounds, method="highs")
    if not res.success:
        return np.zeros(n), 0.0
    return res.x, float(res.x.sum())


def verify(centers: np.ndarray, radii: np.ndarray, tol: float = 1e-12) -> bool:
    """Independent zero-tolerance feasibility check."""
    n = len(centers)
    for i, ((x, y), r) in enumerate(zip(centers, radii)):
        if r < 0 or x - r < -tol or x + r > 1 + tol or y - r < -tol or y + r > 1 + tol:
            return False
        for j in range(i + 1, n):
            if np.linalg.norm(centers[i] - centers[j]) < r + radii[j] - tol:
                return False
    return True
