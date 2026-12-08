"""Interactive playground for the robot path-planning assignment.

Loads a scenario and draws the Bezier path, showing its length (Algorithm 1)
and penalty (Algorithm 2) live while the control points are dragged.

Penalty visualisation:
    - samples of the curve inside a box (with margin) are drawn as dots,
      coloured by how deep they are (colour bar on the right)
    - boxes the curve enters are filled in red, darker for a larger penalty

Usage:
    python playground.py -p ../scenarios/scenario1.csv
    python playground.py -p ../scenarios/scenario3.csv -x 2 3 4 -2.5 6.5 2.5 8.5 -1 -n 1000 -m 0.2

Mouse:
    LMB drag     move a control point P1..P4 (P0 and P5 are fixed)

Keys:
    P            print the current 8 coordinates (ready to paste after -x)
    R            reset to the initial control points
    L            set the path to the straight line from start to goal
    G            one push-out step (see push_out.py)
    H            push out step by step, animated, until feasible (press again to stop)
    C            toggle push-out by clusters of connected boxes / box by box
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import PatchCollection
from matplotlib.patches import Rectangle
from pydantic import BaseModel, NonNegativeFloat, PositiveInt

from path_length import PathParams, path_length
from pathviz import START, GOAL, bezier, control_points
from penalty import Scenario, sample_penalties
from push_out import STRAIGHT_LINE, push_step

PICK_RADIUS_PX = 12
CURVE_SAMPLES = 1000  # resolution used only to draw the curve
BOX_FACE = (0.78, 0.78, 0.78, 1.0)
HIT_FACE = np.array([0.85, 0.15, 0.15])
PUSH_INTERVAL_MS = 80  # time between steps of the animated push-out
MAX_PUSH_STEPS = 300


class Args(BaseModel):
    path: Path
    params: PathParams
    samples: PositiveInt
    margin: NonNegativeFloat


class Playground:
    def __init__(self, boxes: np.ndarray, params: PathParams, N: int, margin: float, title: str):
        self.boxes = boxes
        self.initial = np.array(params.coords, dtype=float).reshape(-1, 2)
        self.free = self.initial.copy()  # P1..P4, the draggable points
        self.N = N
        self.margin = margin
        self.dragging: int | None = None
        self.push_steps = 0
        self.push_clusters = True
        self.pushing = False

        self.fig, self.ax = plt.subplots(figsize=(12, 8))
        if self.fig.canvas.manager is not None:  # None when there is no window (e.g. saving to a file)
            self.fig.canvas.manager.set_window_title(f"playground - {title}")

        # Boxes and their margins are created once and only recoloured on every update
        self.box_patches = PatchCollection(
            [Rectangle((x1, y1), x2 - x1, y2 - y1) for x1, x2, y1, y2 in boxes],
            facecolors=[BOX_FACE] * len(boxes), edgecolors="0.4", zorder=1,
        )
        self.ax.add_collection(self.box_patches)
        if margin:
            self.ax.add_collection(PatchCollection(
                [Rectangle((x1 - margin, y1 - margin), x2 - x1 + 2 * margin, y2 - y1 + 2 * margin) for x1, x2, y1, y2 in boxes],
                facecolors="none", edgecolors="C1", linestyles="--", linewidths=1.0, zorder=2,
            ))

        (self.polygon,) = self.ax.plot([], [], "--", color="C0", lw=1, alpha=0.65, zorder=3, label="control polygon")
        (self.curve,) = self.ax.plot([], [], color="C0", lw=2.2, zorder=4, label="path (green = feasible)")
        self.violations = self.ax.scatter([], [], c=[], s=10, cmap="autumn_r", zorder=5, label="penalized samples")
        (self.handles,) = self.ax.plot([], [], "o", color="C0", ms=10, mec="k", zorder=6, label="P1..P4 (drag)")
        self.ax.plot(*START, "o", color="C2", ms=10, zorder=6, label="start")
        self.ax.plot(*GOAL, "s", color="C4", ms=9, zorder=6, label="goal")
        self.fig.colorbar(self.violations, ax=self.ax, shrink=0.7, label="sample penalty $V_A(t)$")

        self.info = self.ax.text(
            0.01, 0.99, "", transform=self.ax.transAxes, va="top", family="monospace", zorder=7,
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.9),
        )

        self.ax.set_title(f"{title}   (N = {N}, margin = {margin})", fontsize=10)
        self.ax.set_aspect("equal")
        self.ax.grid(alpha=0.3)
        self.ax.set_xlabel("x")
        self.ax.set_ylabel("y")
        self.set_view()

        self.fig.canvas.mpl_connect("button_press_event", self.on_press)
        self.fig.canvas.mpl_connect("motion_notify_event", self.on_motion)
        self.fig.canvas.mpl_connect("button_release_event", self.on_release)
        self.fig.canvas.mpl_connect("key_press_event", self.on_key)
        self.push_timer = self.fig.canvas.new_timer(interval=PUSH_INTERVAL_MS)
        self.push_timer.add_callback(self.on_push_tick)

        self.update()
        self.ax.legend(loc="lower right", fontsize=8, framealpha=0.9)

    def set_view(self):
        """Fixed view around the scenario and the control points, so dragging doesn't rescale the axes."""

        pts = np.vstack([self.boxes[:, [0, 2]], self.boxes[:, [1, 3]], START, GOAL, self.free])
        lo, hi = pts.min(axis=0), pts.max(axis=0)
        pad = 0.06 * (hi - lo).max()
        self.ax.set_xlim(lo[0] - pad, hi[0] + pad)
        self.ax.set_ylim(lo[1] - pad, hi[1] + pad)

    @property
    def params(self) -> PathParams:
        return PathParams(coords=self.free.ravel().tolist())

    def update(self):
        params = self.params
        ctrl = control_points(params.coords)

        self.polygon.set_data(ctrl[:, 0], ctrl[:, 1])
        self.handles.set_data(self.free[:, 0], self.free[:, 1])
        curve = bezier(ctrl, np.linspace(0.0, 1.0, CURVE_SAMPLES))
        self.curve.set_data(curve[:, 0], curve[:, 1])

        length = path_length(params, N=self.N)
        pts, per_sample = sample_penalties(params, self.boxes, N=self.N, margin=self.margin)
        per_box = per_sample.mean(axis=0)
        penalty = per_box.mean()

        # Samples inside some box, coloured by their deepest penalty
        depth = per_sample.max(axis=1)
        inside = depth > 0
        self.violations.set_offsets(pts[inside])
        self.violations.set_array(depth[inside])
        self.violations.set_clim(0.0, max(depth.max(), 1e-9))

        # Boxes hit by the curve, darker the more they are violated
        faces = np.tile(BOX_FACE, (len(self.boxes), 1))
        hit = per_box > 0
        if hit.any():
            alpha = 0.35 + 0.65 * per_box[hit] / per_box[hit].max()
            faces[hit, :3] = (1 - alpha[:, None]) * np.array(BOX_FACE[:3]) + alpha[:, None] * HIT_FACE
        self.box_patches.set_facecolors(faces)

        self.feasible = penalty == 0.0
        self.curve.set_color("C2" if self.feasible else "C3")
        self.info.set_text(
            f"length   {length:.6f}\n"
            f"penalty  {penalty:.6e}\n"
            f"boxes    {hit.sum()} / {len(self.boxes)} hit\n"
            f"feasible {'yes' if self.feasible else 'no'}\n"
            f"push     {self.push_steps} steps, {'clusters' if self.push_clusters else 'box by box'}"
            f"{'  (pushing...)' if self.pushing else ''}\n"
            f"keys     G step, H animate, L line, C mode"
        )
        self.fig.canvas.draw_idle()

    def push(self):
        coords = push_step(self.free.ravel(), self.boxes, N=self.N, margin=self.margin, clusters=self.push_clusters)
        self.free = coords.reshape(-1, 2)
        self.push_steps += 1
        self.update()

    def set_pushing(self, pushing: bool):
        self.pushing = pushing
        if pushing:
            self.push_timer.start()
        else:
            self.push_timer.stop()
        self.update()

    def on_push_tick(self):
        if not self.pushing:
            return
        if self.feasible or self.push_steps >= MAX_PUSH_STEPS:
            self.set_pushing(False)
            return
        self.push()

    def on_press(self, event):
        if event.inaxes is not self.ax or event.button != 1 or self.ax.get_navigate_mode() is not None:
            return
        screen = self.ax.transData.transform(self.free)
        dist = np.hypot(screen[:, 0] - event.x, screen[:, 1] - event.y)
        nearest = int(dist.argmin())
        if dist[nearest] <= PICK_RADIUS_PX:
            self.dragging = nearest

    def on_motion(self, event):
        if self.dragging is None or event.inaxes is not self.ax:
            return
        self.free[self.dragging] = np.clip([event.xdata, event.ydata], -100.0, 100.0)
        self.push_steps = 0
        self.update()

    def on_release(self, _event):
        self.dragging = None

    def on_key(self, event):
        if event.key == "p":
            print(" ".join(f"{c:.4f}" for c in self.free.ravel()))
        elif event.key in ("r", "l"):
            self.free = (self.initial if event.key == "r" else np.array(STRAIGHT_LINE).reshape(-1, 2)).copy()
            self.push_steps = 0
            self.set_pushing(False)
        elif event.key == "g":
            self.set_pushing(False)
            self.push()
        elif event.key == "h":
            self.set_pushing(not self.pushing)
        elif event.key == "c":
            self.push_clusters = not self.push_clusters
            self.update()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Interactive playground to drag the Bezier path and see its length and penalty.")

    parser.add_argument("-p", "--path", help="Path to scenario file. Should contain the coordinates for each box.", required=True)
    parser.add_argument(
        "-x", "--params", help="Initial 8 free coordinates x1 y1 x2 y2 x3 y3 x4 y4.", nargs="+", type=float,
        default=[2.0, 3.0, 4.0, -2.5, 6.5, 2.5, 8.5, -1.0],
    )
    parser.add_argument("-n", "--samples", help="Resolution N for the length and penalty.", default=2000, type=int)
    parser.add_argument("-m", "--margin", help="Size of the safety margin to use.", default=0.1, type=float)

    raw = parser.parse_args()
    args = Args(path=raw.path, params=PathParams(coords=raw.params), samples=raw.samples, margin=raw.margin)

    boxes = Scenario.from_csv(args.path).as_array()
    # Keep a reference: matplotlib only holds weak references to the event callbacks,
    # so an unreferenced Playground would be garbage collected and stop reacting to the mouse
    playground = Playground(boxes, args.params, N=args.samples, margin=args.margin, title=str(args.path))
    plt.show()
