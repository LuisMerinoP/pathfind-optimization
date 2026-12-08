"""Figure of the faster penalty evaluation (section 3.3): which boxes each stage of the pruning skips.

    left    stage 1: the curve lies inside the convex hull of its control points, so inside their
            bounding rectangle; the boxes outside that rectangle are skipped
    right   stage 2: the samples are split in chunks, and only the boxes that overlap the
            bounding rectangle of some chunk are computed

Usage:
    python pruning_figure.py      # writes report/figures/pruning.png
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.collections import PatchCollection  # noqa: E402
from matplotlib.patches import Polygon, Rectangle  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from pathviz import GOAL, START, control_points  # noqa: E402
from penalty import CHUNK_SAMPLES, Scenario, curve_basis, reachable_boxes  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
MARGIN = np.exp(-2)
N = 1000
SKIPPED = (0.9, 0.9, 0.9, 1.0)
KEPT = (0.95, 0.6, 0.2, 1.0)
COMPUTED = (0.85, 0.2, 0.2, 1.0)


def convex_hull(points: np.ndarray) -> np.ndarray:
    """Convex hull of 2D points (monotone chain), in counter-clockwise order."""

    points = sorted(map(tuple, points))

    def turn(origin, a, b) -> float:
        """2D cross product of (a - origin) and (b - origin): positive for a counter-clockwise turn."""
        return (a[0] - origin[0]) * (b[1] - origin[1]) - (a[1] - origin[1]) * (b[0] - origin[0])

    def half(sequence):
        hull: list[tuple[float, float]] = []
        for point in sequence:
            while len(hull) >= 2 and turn(hull[-2], hull[-1], point) <= 0:
                hull.pop()
            hull.append(point)
        return hull[:-1]

    return np.array(half(points) + half(points[::-1]))


def boxes_patch(boxes: np.ndarray, colors) -> PatchCollection:
    return PatchCollection(
        [Rectangle((x1, y1), x2 - x1, y2 - y1) for x1, x2, y1, y2 in boxes], facecolors=colors, edgecolors="0.55", linewidths=0.5,
    )


def main():
    boxes = Scenario.from_csv(ROOT / "scenarios" / "scenario3.csv").as_array()
    coords = json.loads((ROOT / "report" / "figures" / "scenario3" / "solution.json").read_text())["best"]
    ctrl = control_points(coords)
    pts = curve_basis(N) @ ctrl

    # Stage 1: boxes that overlap the bounding rectangle of the control points
    reachable = reachable_boxes(ctrl, boxes, MARGIN)
    lower, upper = ctrl.min(axis=0), ctrl.max(axis=0)

    # Stage 2: boxes that overlap the bounding rectangle of some chunk of samples
    chunk_count = -(-N // CHUNK_SAMPLES)
    chunks = [pts[index * CHUNK_SAMPLES:(index + 1) * CHUNK_SAMPLES] for index in range(chunk_count)]
    chunk_rects = [(chunk.min(axis=0), chunk.max(axis=0)) for chunk in chunks]
    x1, x2, y1, y2 = boxes.T
    computed = np.zeros(len(boxes), dtype=bool)
    for low, high in chunk_rects:
        computed |= reachable & (x1 - MARGIN <= high[0]) & (x2 + MARGIN >= low[0]) & (y1 - MARGIN <= high[1]) & (y2 + MARGIN >= low[1])

    fig, axes = plt.subplots(1, 2, figsize=(14, 6.2), sharex=True, sharey=True)
    titles = [
        f"Stage 1: bounding rectangle of the control points\n{reachable.sum()} of {len(boxes)} boxes kept, {len(boxes) - reachable.sum()} skipped",
        f"Stage 2: bounding rectangles of the {chunk_count} chunks of {CHUNK_SAMPLES} samples\n"
        f"{computed.sum()} of {len(boxes)} boxes computed (only for the chunks they overlap)",
    ]
    for ax, title in zip(axes, titles):
        ax.plot(pts[:, 0], pts[:, 1], color="C0", lw=2.2, zorder=6, label="curve")
        ax.plot(*START, "o", color="C2", ms=8, zorder=7)
        ax.plot(*GOAL, "s", color="C4", ms=7, zorder=7)
        ax.set_title(title, fontsize=10)
        ax.set_aspect("equal")
        ax.grid(alpha=0.25)

    left, right = axes
    left.add_collection(boxes_patch(boxes, [KEPT if keep else SKIPPED for keep in reachable]))
    left.add_patch(Polygon(convex_hull(ctrl), closed=True, facecolor=(0.2, 0.4, 0.8, 0.15), edgecolor="C0", lw=1, zorder=4,
                           label="convex hull of the control points"))
    left.add_patch(Rectangle(lower, *(upper - lower), fill=False, edgecolor="k", linestyle="--", lw=1.4, zorder=5,
                             label="bounding rectangle"))
    left.plot(ctrl[:, 0], ctrl[:, 1], "o--", color="0.3", ms=5, lw=0.8, zorder=6, label="control points")
    left.plot([], [], "s", color=KEPT, ms=9, label="box kept (overlaps the rectangle)")
    left.plot([], [], "s", color=SKIPPED, mec="0.55", ms=9, label="box skipped (penalty 0 for sure)")
    left.legend(fontsize=8, loc="lower left", framealpha=0.95)

    right.add_collection(boxes_patch(boxes, [COMPUTED if keep else SKIPPED for keep in computed]))
    for low, high in chunk_rects:
        right.add_patch(Rectangle(low, *(high - low), fill=False, edgecolor="k", lw=0.9, zorder=5))
    right.plot([], [], "s", color="none", mec="k", ms=9, label="bounding rectangle of a chunk")
    right.plot([], [], "s", color=COMPUTED, ms=9, label="box computed")
    right.plot([], [], "s", color=SKIPPED, mec="0.55", ms=9, label="box skipped")
    right.legend(fontsize=8, loc="lower left", framealpha=0.95)

    span = np.vstack([ctrl, START, GOAL])
    pad = 2.5
    left.set_xlim(span[:, 0].min() - pad, span[:, 0].max() + pad)
    left.set_ylim(span[:, 1].min() - pad, span[:, 1].max() + pad)
    fig.suptitle("Faster penalty evaluation: scenario 3, final path of part 4 (margin e^-2 around the boxes)", fontsize=11)
    fig.tight_layout()
    out = ROOT / "report" / "figures" / "pruning.png"
    fig.savefig(out, dpi=110)
    print(f"{out}: stage 1 keeps {reachable.sum()} boxes, stage 2 computes {computed.sum()}")


if __name__ == "__main__":
    main()
