"""Constraint violation of the Bezier path for the robot path-planning assignment.

Implements the penalty of Algorithm 2: the curve is sampled at N points and, for
every box expanded by a margin, each sample gets a value that is 0 outside the
box and grows the deeper it is inside. The total is the average over samples
and boxes, so a path is feasible when the penalty is 0.

Usage:
    python penalty.py -p ../scenarios/scenario1.csv
    python penalty.py -p ../scenarios/scenario1.csv -x 2 3 4 -2.5 6.5 2.5 8.5 -1
    python penalty.py -p ../scenarios/scenario1.csv -x ... -n 1000000 -m 0.1
"""

import argparse
from functools import lru_cache
from math import comb
from pathlib import Path

import numpy as np
from pydantic import BaseModel, NonNegativeFloat, PositiveInt, model_validator

from path_length import DEGREE, PathParams
from pathviz import control_points


class Box(BaseModel):
    """Axis-aligned rectangle (x1, x2, y1, y2) with x1 <= x2 and y1 <= y2."""

    x1: float
    x2: float
    y1: float
    y2: float

    @model_validator(mode="after")
    def check_corners(self) -> "Box":
        if self.x1 > self.x2 or self.y1 > self.y2:
            raise ValueError(f"invalid box corners: {self}")
        return self


class Scenario(BaseModel):
    boxes: list[Box]

    @classmethod
    def from_csv(cls, path: Path) -> "Scenario":
        data = np.loadtxt(path, skiprows=1, delimiter=",", ndmin=2)
        return cls(boxes=[Box(x1=x1, x2=x2, y1=y1, y2=y2) for x1, x2, y1, y2 in data])

    def as_array(self) -> np.ndarray:
        """Boxes as an (M, 4) matrix with columns x1, x2, y1, y2."""

        return np.array([[b.x1, b.x2, b.y1, b.y2] for b in self.boxes])


@lru_cache(maxsize=8)
def curve_basis(N: int) -> np.ndarray:
    """Bernstein polynomials b_{5,k}(t_i) for t_i = i/N, i = 1..N, as an (N, 6) matrix.

    It only depends on N, so it is computed once and reused across evaluations.
    """

    t = np.arange(1, N + 1) / N
    basis = np.column_stack([comb(DEGREE, k) * t**k * (1.0 - t) ** (DEGREE - k) for k in range(DEGREE + 1)])
    basis.flags.writeable = False
    return basis


def sample_penalties(params: PathParams, boxes: np.ndarray, N: int = 2000, margin: float = 0.1) -> tuple[np.ndarray, np.ndarray]:
    """Penalty V_A(t_i) of every sample of the curve against every box.

    Parameters
    ----------
    params : PathParams
        Free coordinates of the interior control points.
    boxes : np.ndarray
        Matrix with the corners of the M boxes of the scenario, of size (M, 4)
    N : int, optional
        Resolution N_V of the Riemann sum, by default 2000
    margin : float, optional
        Safety margin epsilon around the boxes, by default 0.1

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        The samples B(t_i) of the curve, of size (N, 2), and their penalties, of size (N, M).
    """

    pts = curve_basis(N) @ control_points(params.coords)  # B(t_i), shape (N, 2)
    x, y = pts[:, 0:1], pts[:, 1:2]  # (N, 1) to broadcast against the M boxes
    x1, x2, y1, y2 = boxes.T

    vx = np.maximum(0.0, np.minimum(x - x1 + margin, x2 - x + margin))
    vy = np.maximum(0.0, np.minimum(y - y1 + margin, y2 - y + margin))
    return pts, np.minimum(vx, vy)


def box_penalties(params: PathParams, boxes: np.ndarray, N: int = 2000, margin: float = 0.1) -> np.ndarray:
    """Penalty V_A of each box, as in equation (3): a vector of size M."""

    return sample_penalties(params, boxes, N=N, margin=margin)[1].mean(axis=0)


def penalty(params: PathParams, boxes: np.ndarray, N: int = 2000, margin: float = 0.1) -> float:
    """Total penalty V_total of Algorithm 2: the average of the penalty of every box."""

    return float(box_penalties(params, boxes, N=N, margin=margin).mean())


class Args(BaseModel):
    path: Path
    params: PathParams
    samples: PositiveInt
    margin: NonNegativeFloat


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compute the constraint violation of a Bezier path in a scenario.")

    parser.add_argument("-p", "--path", help="Path to scenario file. Should contain the coordinates for each box.", required=True)
    parser.add_argument(
        "-x", "--params", help="The 8 free coordinates x1 y1 x2 y2 x3 y3 x4 y4.", nargs="+", type=float,
        default=[2.0, 3.0, 4.0, -2.5, 6.5, 2.5, 8.5, -1.0],
    )
    parser.add_argument("-n", "--samples", help="Number of samples along the curve.", default=2000, type=int)
    parser.add_argument("-m", "--margin", help="Size of the safety margin to use.", default=0.1, type=float)

    raw = parser.parse_args()
    args = Args(path=raw.path, params=PathParams(coords=raw.params), samples=raw.samples, margin=raw.margin)

    boxes = Scenario.from_csv(args.path).as_array()
    per_box = box_penalties(args.params, boxes, N=args.samples, margin=args.margin)

    for i in np.flatnonzero(per_box):
        x1, x2, y1, y2 = boxes[i]
        print(f"box {i + 1} ({x1:.2f}, {x2:.2f}, {y1:.2f}, {y2:.2f}): {per_box[i]:.6e}")

    print(f"penalty: {per_box.mean():.6e}")
    print(f"feasible: {'yes' if per_box.mean() == 0.0 else 'no'}")
