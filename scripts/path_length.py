"""Length of the Bezier path for the robot path-planning assignment.

Uses the same encoding as pathviz.py: a degree-5 Bezier curve with
P0 = (0,0) and P5 = (10,0) fixed, and the 8 free coordinates P1..P4.

Usage:
    python path_length.py                              # hard-coded solution from pathviz.py
    python path_length.py -x 2 3 4 -2.5 6.5 2.5 8.5 -1
    python path_length.py -x ... -n 10000              # more samples along the curve
"""

import argparse
from functools import lru_cache
from math import comb

import numpy as np
from pydantic import BaseModel, Field, PositiveInt

from pathviz import control_points

NUM_FREE_COORDS = 8
DEGREE = 5


class PathParams(BaseModel):
    """Free coordinates of the interior control points P1..P4, as x1, y1, ..., x4, y4."""

    coords: list[float] = Field(min_length=NUM_FREE_COORDS, max_length=NUM_FREE_COORDS)


@lru_cache(maxsize=8)
def derivative_basis(N: int) -> np.ndarray:
    """Bernstein polynomials b_{4,k}(t_i) for t_i = i/N, i = 1..N, as an (N, 5) matrix.

    It only depends on N, so it is computed once and reused across fitness evaluations.
    """

    t = np.arange(1, N + 1) / N
    n = DEGREE - 1
    basis = np.column_stack([comb(n, k) * t**k * (1.0 - t) ** (n - k) for k in range(n + 1)])
    basis.flags.writeable = False
    return basis


def path_length(params: PathParams, N: int = 2000) -> float:
    """Arc length of the Bezier curve via the right-endpoint Riemann sum of Algorithm 1.

    L ~= 5/N * sum_i || sum_k b_{4,k}(t_i) (P_{k+1} - P_k) ||

    Parameters
    ----------
    params : PathParams
        Free coordinates of the interior control points.
    N : int, optional
        Resolution N_F of the Riemann sum, by default 2000

    Returns
    -------
    float
        Length of the curve.
    """

    ctrl = control_points(params.coords)
    velocity = derivative_basis(N) @ np.diff(ctrl, axis=0)  # B'(t_i) / 5, shape (N, 2)
    return DEGREE / N * float(np.hypot(velocity[:, 0], velocity[:, 1]).sum())


class Args(BaseModel):
    params: PathParams
    samples: PositiveInt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compute the length of a Bezier path.")

    parser.add_argument(
        "-x", "--params", help="The 8 free coordinates x1 y1 x2 y2 x3 y3 x4 y4.", nargs="+", type=float,
        default=[2.0, 3.0, 4.0, -2.5, 6.5, 2.5, 8.5, -1.0],
    )
    parser.add_argument("-n", "--samples", help="Number of samples along the curve.", default=2000, type=int)

    raw = parser.parse_args()
    args = Args(params=PathParams(coords=raw.params), samples=raw.samples)

    print(f"{path_length(args.params, N=args.samples):.6f}")
