"""Minimal visualisation + evaluation for the robot path-planning assignment.

Assumes a degree-5 Bezier curve with P0 = (0,0) and P5 = (10,0) fixed,
encoded by the 8 free coordinates P1..P4.
"""

import csv
import sys
from math import comb
import argparse

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

START = np.array([0.0, 0.0])
GOAL = np.array([10.0, 0.0])


def control_points(params, num_points=6, start=START, goal=GOAL):
    """
    Encode a list of parameters into a matrix of control points.

    `params` holds the num_points - 2 free interior points P1..P_{n-1};
    the endpoints P0 = START and P5 = GOAL are fixed.
    """

    params = np.asarray(params, dtype=float).reshape(-1, 2)

    assert params.shape == (num_points - 2, 2), f"expected {2 * (num_points - 2)} free coordinates, got {params.size}"

    return np.vstack([start, params, goal])


def bezier(ctrl, t):
    """
    Evaluate a Bezier curve of arbitrary degree at the values in t between 0 and 1.

    """

    ctrl = np.asarray(ctrl, dtype=float)
    n = len(ctrl) - 1
    t = np.atleast_1d(t)

    pts = np.zeros((t.size, 2))
    for k in range(n + 1):
        bernstein_poly = comb(n, k) * t**k * (1.0 - t) ** (n - k)
        pts += bernstein_poly[:, None] * ctrl[k]

    return pts


# ------------------------------------------------------------ plotting
def plot_scene(boxes: np.ndarray, ctrl: np.ndarray, ax=None, N: int = 2000, margin: float = 0.0, show_solution: bool = True):
    """Draws the scenario with the solution. Each box is drawin in gray with a margin drawin in
    dashed line in orange.

    Parameters
    ----------
    boxes : np.ndarray
        Matrix with the corners of the N boxes of the scenario, a matrix of size (N, 4)
    ctrl : np.ndarray
        Matrix with the control points of the bezier curve.
    ax : Axes, optional
        Axis where to draw the plot, by default None
    N : int, optional
        Number of samples to take from the bezier curve, by default 2000
    margin : float, optional
        Size of the safety margin around the boxes, by default 0.0
    show_solution : bool, optional
        Whether to draw the bezier curve or only the scenario, by default True
    """

    if ax is None:
        _, ax = plt.subplots(figsize=(7.5, 4.0))

    for x1, x2, y1, y2 in boxes:
        ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, facecolor="0.78", edgecolor="0.4", zorder=1))
        if margin:
            ax.add_patch(
                Rectangle(
                    (x1 - margin, y1 - margin),
                    x2 - x1 + 2 * margin,
                    y2 - y1 + 2 * margin,
                    fill=False,
                    edgecolor="C1",
                    linestyle="--",
                    lw=1.0,
                    zorder=2,
                    label="safety margin" if not any(p.get_label() == "safety margin" for p in ax.patches) else None,
                )
            )

    if show_solution:
        ctrl = np.asarray(ctrl, dtype=float)
        curve = bezier(ctrl, np.linspace(0.0, 1.0, N))
        ax.plot(ctrl[:, 0], ctrl[:, 1], "o--", color="C0", ms=4, lw=1, alpha=0.65, label="control polygon", zorder=3)
        ax.plot(curve[:, 0], curve[:, 1], color="C3", lw=2.2, label="path", zorder=4)

    ax.plot(*ctrl[0], "o", color="C2", ms=9, label="start", zorder=5)
    ax.plot(*ctrl[-1], "s", color="C4", ms=8, label="goal", zorder=5)

    ax.set_aspect("equal")
    ax.margins(0.06)
    ax.grid(alpha=0.3)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.legend(loc="best", fontsize=8, framealpha=0.9)
    return ax


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Basic plotting utility for drawing scenarios and paths.")

    parser.add_argument("-p", "--path", help="Path to scenario file. Should contain the coordinates for each box.", default="scenario1.csv")
    parser.add_argument("-d", "--draw_path", help="Whether to draw the path or not.", action="store_true")
    parser.add_argument("-m", "--margin", help="Size of the safety margin to use.", default=0.0, type=float)

    args = parser.parse_args()

    # Hard-coded solution, replace with your own
    params = np.array([2.0, 3.0, 4.0, -2.5, 6.5, 2.5, 8.5, -1.0])

    boxes = np.loadtxt(args.path, skiprows=1, delimiter=",")
    ctrl = control_points(params)

    fig, ax = plt.subplots(figsize=(12, 8))
    print(type(ax))
    ax = plot_scene(boxes, ctrl, ax=ax, show_solution=args.draw_path, margin=args.margin)
    ax.set_title(f"{args.path}", fontsize=10)
    plt.tight_layout()
    plt.savefig(args.path[:-4] + ".png")
    plt.show()
