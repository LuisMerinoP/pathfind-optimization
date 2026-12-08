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
from typing import NamedTuple

import numpy as np
import numpy.typing as npt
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


CHUNK_SAMPLES = 64  # samples per chunk when pruning the penalty


@lru_cache(maxsize=8)
def curve_basis(N: int) -> np.ndarray:
    """Bernstein polynomials b_{5,k}(t_i) for t_i = i/N, i = 1..N, as an (N, 6) matrix.

    It only depends on N, so it is computed once and reused across evaluations.
    """

    t = np.arange(1, N + 1) / N
    basis = np.column_stack([comb(DEGREE, k) * t**k * (1.0 - t) ** (DEGREE - k) for k in range(DEGREE + 1)])
    basis.flags.writeable = False
    return basis


def reachable_boxes(ctrl: np.ndarray, boxes: np.ndarray, margin: float) -> np.ndarray:
    """Boolean mask of the boxes (expanded by the margin) that the curve can possibly touch.

    A Bezier curve always lies inside the convex hull of its control points, so it also lies
    inside their bounding rectangle. A box that does not overlap that rectangle gets a penalty
    of exactly 0 at every sample and can be skipped without changing the result.
    """

    lower, upper = ctrl.min(axis=0), ctrl.max(axis=0)
    x1, x2, y1, y2 = boxes.T
    return (x1 - margin <= upper[0]) & (x2 + margin >= lower[0]) & (y1 - margin <= upper[1]) & (y2 + margin >= lower[1])


def sample_penalties(
    params: PathParams, boxes: np.ndarray, N: int = 2000, margin: float = 0.1, prune: bool = True
) -> tuple[np.ndarray, np.ndarray]:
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
    prune : bool, optional
        Only compute the boxes the curve can reach (see reachable_boxes); the others are 0. By default True

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        The samples B(t_i) of the curve, of size (N, 2), and their penalties, of size (N, M).
    """

    ctrl = control_points(params.coords)
    pts = curve_basis(N) @ ctrl  # B(t_i), shape (N, 2)
    reachable = reachable_boxes(ctrl, boxes, margin) if prune else np.ones(len(boxes), dtype=bool)

    penalties = np.zeros((N, len(boxes)))
    penalties[:, reachable] = _penalties(pts, boxes[reachable], margin)
    return pts, penalties


def _penalties(pts: np.ndarray, boxes: np.ndarray, margin: float) -> np.ndarray:
    """Penalty of every sample against every box, of size (N, M), as in lines 11-17 of Algorithm 2."""

    x, y = pts[:, 0:1], pts[:, 1:2]  # (N, 1) to broadcast against the M boxes
    x1, x2, y1, y2 = boxes.T

    vx = np.maximum(0.0, np.minimum(x - x1 + margin, x2 - x + margin))
    vy = np.maximum(0.0, np.minimum(y - y1 + margin, y2 - y + margin))
    return np.minimum(vx, vy)


def box_penalties(params: PathParams, boxes: np.ndarray, N: int = 2000, margin: float = 0.1, prune: bool = True) -> np.ndarray:
    """Penalty V_A of each box, as in equation (3): a vector of size M."""

    return sample_penalties(params, boxes, N=N, margin=margin, prune=prune)[1].mean(axis=0)


def penalty(params: PathParams, boxes: np.ndarray, N: int = 2000, margin: float = 0.1, prune: bool = True) -> float:
    """Total penalty V_total of Algorithm 2: the average of the penalty of every box.

    With `prune`, only the (sample, box) pairs that can be non-zero are computed, in two stages:
        1. boxes outside the bounding rectangle of the control points are skipped (convex hull property)
        2. the samples are split in chunks of CHUNK_SAMPLES, and each chunk is only compared
           against the boxes that overlap the chunk's own bounding rectangle
    The skipped pairs are exactly 0, so the result is the same as without pruning.
    """

    if not prune:
        return float(box_penalties(params, boxes, N=N, margin=margin, prune=False).mean())

    pairs = chunk_penalties(control_points(params.coords), boxes, N, margin)
    return float(pairs.values.sum() / (N * len(boxes)))


class ChunkPenalties(NamedTuple):
    """Penalties of the (chunk, box) pairs that can be non-zero; every other pair is exactly 0.

    Each row is one pair: `box` is the index of the box in the scenario, and `sample` / `values`
    hold the index and penalty of the CHUNK_SAMPLES samples of the chunk (padding has value 0).
    """

    sample: npt.NDArray[np.intp]  # (pairs, CHUNK_SAMPLES)
    box: npt.NDArray[np.intp]  # (pairs,)
    values: npt.NDArray[np.float64]  # (pairs, CHUNK_SAMPLES)


def chunk_penalties(ctrl: np.ndarray, boxes: np.ndarray, N: int, margin: float) -> ChunkPenalties:
    """Pruned penalty computation used by `penalty`, in two stages:

    1. boxes outside the bounding rectangle of the control points are skipped (convex hull property)
    2. the samples are split in chunks of CHUNK_SAMPLES, and each chunk is only compared
       against the boxes that overlap the chunk's own bounding rectangle
    """

    empty = ChunkPenalties(
        sample=np.empty((0, CHUNK_SAMPLES), dtype=np.intp), box=np.empty(0, dtype=np.intp), values=np.empty((0, CHUNK_SAMPLES))
    )
    candidates = np.flatnonzero(reachable_boxes(ctrl, boxes, margin))
    if candidates.size == 0:
        return empty

    # Chunks of samples, padding the last one with NaN (fmin/fmax below turn the padding into 0)
    pts = curve_basis(N) @ ctrl
    chunk_count = -(-N // CHUNK_SAMPLES)
    padded = np.full((chunk_count * CHUNK_SAMPLES, 2), np.nan)
    padded[:N] = pts
    chunks = padded.reshape(chunk_count, CHUNK_SAMPLES, 2)
    lower, upper = np.nanmin(chunks, axis=1), np.nanmax(chunks, axis=1)  # (chunk_count, 2)

    x1, x2, y1, y2 = boxes[candidates].T
    overlap = (
        (x1 - margin <= upper[:, 0:1]) & (x2 + margin >= lower[:, 0:1])
        & (y1 - margin <= upper[:, 1:2]) & (y2 + margin >= lower[:, 1:2])
    )  # (chunk_count, candidates)
    chunk_index, candidate_index = np.nonzero(overlap)
    if chunk_index.size == 0:
        return empty

    # One row per overlapping (chunk, box) pair
    box = candidates[candidate_index]
    x, y = chunks[chunk_index, :, 0], chunks[chunk_index, :, 1]
    bx1, bx2, by1, by2 = (column[:, None] for column in boxes[box].T)
    vx = np.fmax(0.0, np.fmin(x - bx1 + margin, bx2 - x + margin))
    vy = np.fmax(0.0, np.fmin(y - by1 + margin, by2 - y + margin))
    sample = chunk_index[:, None] * CHUNK_SAMPLES + np.arange(CHUNK_SAMPLES)
    return ChunkPenalties(sample=sample, box=box, values=np.fmin(vx, vy))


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
