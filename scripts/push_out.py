"""Push-out repair: deform the Bezier path so that it gets pushed out of the boxes.

The curve is linear in its control points, B(t) = sum_k b_{5,k}(t) P_k, so moving P_k by d
moves every sample B(t_i) by b_{5,k}(t_i) * d. One push step:

    1. finds the samples inside a box (expanded by the margin)
    2. for every penalized box, picks the side the samples inside it escape through: across the
       direction the curve crosses the box (escaping along it would only slide the samples along
       the curve), on the side closest to their centroid. All the samples inside that box escape
       coherently through the same side; each sample's escape vector is its distance to that side,
       plus a small overshoot
    3. finds the move of the free control points P1..P4 whose induced displacement of those
       samples best matches their escape vectors (ridge-regularized least squares, a 4x4 system),
       limited to MAX_MOVE per control point and step

Repeating the step pushes the curve out of the boxes. In a narrow gap the pushes from both
sides compete, so the curve settles in the gap when it is wide enough.

With `clusters` (the default), boxes whose expanded rectangles overlap are grouped into one
obstacle, since the gap between them is narrower than the margin and cannot be crossed anyway.
The bounding walls of the room (the boxes touching the scenario's outer bounding rectangle) are
left out of the grouping: otherwise every inner wall attached to them would merge into a single
cluster spanning the whole room. Step 2 is then done per cluster: for each of the two directions
across the crossing direction, every sample walks until it is clear of the whole cluster, and the
cluster escapes in the direction with the smallest total distance. Pushing per box would push
samples out of one box straight into its neighbour.

Usage:
    python push_out.py -p ../scenarios/scenario1.csv                 # from the straight line
    python push_out.py -p ../scenarios/scenario3.csv -s 100 -x 2 0 4 0 6 0 8 0
"""

import argparse
from functools import lru_cache
from pathlib import Path

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, NonNegativeFloat, PositiveInt

from path_length import PathParams, path_length
from pathviz import control_points
from penalty import Scenario, chunk_penalties, curve_basis, penalty

FloatArray = npt.NDArray[np.float64]

BOUND = 100.0
STRAIGHT_LINE = [2.0, 0.0, 4.0, 0.0, 6.0, 0.0, 8.0, 0.0]  # P1..P4 evenly spaced on the start-goal segment
OVERSHOOT = 0.01  # push the samples slightly past the side of the box, so they end up outside
RIDGE = 1e-3  # regularization of the least squares, relative to the size of the system
MAX_MOVE = 0.5  # maximum displacement of a control point in one step


def box_clusters(boxes: FloatArray, margin: float) -> npt.NDArray[np.intp]:
    """Cluster label of every box: boxes whose rectangles, expanded by the margin, overlap are connected.

    The bounding walls (boxes touching the outer bounding rectangle of the scenario) connect to nothing,
    so each of them is a cluster on its own.
    """

    return _box_clusters(boxes.tobytes(), boxes.shape, margin)


@lru_cache(maxsize=8)
def _box_clusters(boxes_bytes: bytes, shape: tuple[int, ...], margin: float) -> npt.NDArray[np.intp]:
    boxes = np.frombuffer(boxes_bytes).reshape(shape)
    x1, x2, y1, y2 = boxes[:, 0:1], boxes[:, 1:2], boxes[:, 2:3], boxes[:, 3:4]
    touching = (x1 - margin <= x2.T + margin) & (x2 + margin >= x1.T - margin) & (y1 - margin <= y2.T + margin) & (y2 + margin >= y1.T - margin)
    walls = bounding_walls(boxes)
    touching &= ~walls[:, None] & ~walls[None, :]

    # Union-find over the touching pairs
    parent = np.arange(len(boxes))

    def root(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = int(parent[index])
        return index

    for first, second in zip(*np.nonzero(np.triu(touching, k=1))):
        parent[root(int(first))] = root(int(second))
    labels = np.array([root(index) for index in range(len(boxes))])
    labels.flags.writeable = False
    return labels


def bounding_walls(boxes: FloatArray) -> npt.NDArray[np.bool_]:
    """Boxes that touch the outer bounding rectangle of the scenario, i.e. the walls of the room."""

    x1, x2, y1, y2 = boxes.T
    return (x1 <= x1.min()) | (x2 >= x2.max()) | (y1 <= y1.min()) | (y2 >= y2.max())


def clearance(along: FloatArray, across: FloatArray, boxes: FloatArray, axis: int, direction: float, margin: float) -> FloatArray:
    """Coordinate where each sample is clear of all the (expanded) boxes, walking along `axis` in `direction`.

    `along` is the coordinate of the samples on `axis` and `across` the other one. Boxes are columns
    x1, x2, y1, y2; a sample inside one box jumps to its side, possibly into another box, and so on.
    """

    lower_along, upper_along = (boxes[:, 0], boxes[:, 1]) if axis == 0 else (boxes[:, 2], boxes[:, 3])
    lower_across, upper_across = (boxes[:, 2], boxes[:, 3]) if axis == 0 else (boxes[:, 0], boxes[:, 1])
    lower_along, upper_along = lower_along - margin, upper_along + margin
    in_band = (across[:, None] >= lower_across - margin) & (across[:, None] <= upper_across + margin)  # (samples, boxes)

    position = along.copy()
    for _ in range(len(boxes)):
        inside = in_band & (position[:, None] > lower_along) & (position[:, None] < upper_along)
        if not inside.any():
            break
        blocked = inside.any(axis=1)
        exits = np.where(inside[blocked], upper_along if direction > 0 else lower_along, np.nan)
        position[blocked] = np.nanmax(exits, axis=1) if direction > 0 else np.nanmin(exits, axis=1)
    return position


def push_step(
    coords: FloatArray, boxes: FloatArray, N: int = 1000, margin: float = 0.1, clusters: bool = True,
    rng: np.random.Generator | None = None, directions: dict[tuple[int, int], float] | None = None,
) -> FloatArray:
    """One push-out step: returns the new 8 free coordinates (unchanged if the path is feasible).

    By default each crossing of a cluster escapes in the direction with the smallest total distance.
    With `directions` (clusters only), the direction of each (cluster, axis) is taken from it when
    present; otherwise it is chosen (the shortest one, or at random with `rng`, with probability
    inversely proportional to its total distance) and stored in it, so that the following steps keep
    pushing the same way. Different directions lead the curve around different sides of the
    clusters, i.e. to different routes.
    """

    ctrl = control_points(coords)
    pairs = chunk_penalties(ctrl, boxes, N, margin)
    rows, columns = np.nonzero(pairs.values > 0.0)
    if rows.size == 0:
        return np.asarray(coords, dtype=float)

    samples, box_ids = pairs.sample[rows, columns], pairs.box[rows]
    pts = curve_basis(N) @ ctrl
    escapes = np.zeros((N, 2))

    if clusters:
        labels = box_clusters(boxes, margin)
        sample_labels = labels[box_ids]
        for label in np.unique(sample_labels):
            members = boxes[labels == label]
            inside = np.unique(samples[sample_labels == label])

            # Walk across the crossing direction, both ways, and keep the way with the smallest total distance
            crossing_x, crossing_y = np.abs(pts[inside[-1]] - pts[inside[0]])
            axis = 1 if crossing_x >= crossing_y else 0
            along, across = pts[inside, axis], pts[inside, 1 - axis]
            options = [clearance(along, across, members, axis, direction, margin) - along for direction in (1.0, -1.0)]
            distances = [np.abs(option).sum() for option in options]
            if directions is None:
                best = options[int(np.argmin(distances))]
            else:
                key = (int(label), axis)
                if key not in directions:
                    if rng is None:
                        directions[key] = 1.0 if distances[0] <= distances[1] else -1.0
                    else:
                        inverse = 1.0 / (np.array(distances) + 1e-12)
                        directions[key] = 1.0 if rng.random() < inverse[0] / inverse.sum() else -1.0
                best = options[0] if directions[key] > 0 else options[1]
            escapes[inside, axis] += best + np.sign(best) * OVERSHOOT
    else:
        for box_id in np.unique(box_ids):
            _escape_box(escapes, samples[box_ids == box_id], pts, boxes[box_id], margin)

    return _solve_move(coords, escapes, np.unique(samples), N)


def _escape_box(escapes: FloatArray, samples: npt.NDArray[np.intp], pts: FloatArray, box: FloatArray, margin: float):
    """Per-box escape: adds to `escapes` the move of the samples inside `box` out of it."""

    inside = np.sort(samples)
    x1, x2, y1, y2 = box
    x1, x2, y1, y2 = x1 - margin, x2 + margin, y1 - margin, y2 + margin
    centroid_x, centroid_y = pts[inside].mean(axis=0)

    # Escape across the crossing direction, through the side closest to the centroid:
    # 0 left, 1 right, 2 bottom, 3 top
    crossing_x, crossing_y = np.abs(pts[inside[-1]] - pts[inside[0]])
    if crossing_x >= crossing_y:
        side = 2 if centroid_y - y1 <= y2 - centroid_y else 3
    else:
        side = 0 if centroid_x - x1 <= x2 - centroid_x else 1
    if side == 0:
        escapes[inside, 0] += x1 - pts[inside, 0] - OVERSHOOT
    elif side == 1:
        escapes[inside, 0] += x2 - pts[inside, 0] + OVERSHOOT
    elif side == 2:
        escapes[inside, 1] += y1 - pts[inside, 1] - OVERSHOOT
    else:
        escapes[inside, 1] += y2 - pts[inside, 1] + OVERSHOOT


def _solve_move(coords: FloatArray, escapes: FloatArray, moved: npt.NDArray[np.intp], N: int) -> FloatArray:
    """Least squares: move of P1..P4 (columns 1..4 of the basis) that best produces the escapes."""

    weights = curve_basis(N)[moved][:, 1:5]  # (samples, 4)
    normal = weights.T @ weights
    normal += RIDGE * np.trace(normal) / 4 * np.eye(4)
    delta = np.linalg.solve(normal, weights.T @ escapes[moved])  # (4, 2): one move per control point
    largest = np.hypot(delta[:, 0], delta[:, 1]).max()
    if largest > MAX_MOVE:
        delta *= MAX_MOVE / largest

    return np.clip(np.asarray(coords, dtype=float) + delta.ravel(), -BOUND, BOUND)


def push_out(
    coords: FloatArray, boxes: FloatArray, N: int = 1000, margin: float = 0.1, max_steps: int = 50, clusters: bool = True,
    rng: np.random.Generator | None = None, directions: dict[tuple[int, int], float] | None = None,
    trace: list[FloatArray] | None = None, patience: int | None = None, min_improvement: float = 0.01,
) -> tuple[FloatArray, int]:
    """Repeats push steps until the path is feasible or `max_steps` is reached.

    With `patience`, it also stops when the push stalls: when the penalty has not dropped by at least
    `min_improvement` (a fraction) over the last `patience` steps. Paths that can be repaired keep being
    pushed until they are feasible, and the ones that cannot are dropped early.

    By default every step takes the shortest escape of every crossing. With `rng` or `directions`, the
    escape direction of each cluster is kept for the whole run instead (see push_step): the ones given
    in `directions` are used as they are, and the new ones (the shortest, or random with `rng`) are
    added to it in the order the clusters are met.
    With `trace`, the coordinates before every step and the final ones are appended to it.
    Returns the new coordinates and the number of steps applied.
    """

    current = np.asarray(coords, dtype=float)
    if rng is not None and directions is None:
        directions = {}
    history: list[float] = []
    for step in range(max_steps):
        if trace is not None:
            trace.append(current)
        violation = penalty(PathParams(coords=current.tolist()), boxes, N=N, margin=margin)
        if violation == 0.0:
            return current, step
        history.append(violation)
        if patience is not None and len(history) > patience and violation > (1.0 - min_improvement) * history[-1 - patience]:
            return current, step
        current = push_step(current, boxes, N=N, margin=margin, clusters=clusters, rng=rng, directions=directions)
    if trace is not None:
        trace.append(current)
    return current, max_steps


def path_score(coords: FloatArray, boxes: FloatArray, N: int, margin: float) -> tuple[bool, float]:
    """Sort key with Deb's rules: feasible paths first and shorter is better; infeasible ones by penalty."""

    params = PathParams(coords=np.asarray(coords).tolist())
    violation = penalty(params, boxes, N=N, margin=margin)
    return (violation > 0.0, violation if violation > 0.0 else path_length(params, N=N))


def push_out_rollout(
    coords: FloatArray, boxes: FloatArray, N: int = 1000, margin: float = 0.1, max_steps: int = 50,
    trace: list[FloatArray] | None = None,
) -> tuple[FloatArray, dict[tuple[int, int], float]]:
    """Push-out that chooses the escape direction of each cluster by looking ahead (clusters only).

    1. run the push-out, taking the shortest direction for the clusters not decided yet
    2. at the first undecided cluster it met, run the push-out to the end once with each direction,
       and keep the direction whose final path is best (path_score: feasible first, then shorter)
    3. repeat until every cluster the final path met is decided

    With `trace`, the steps of the final push-out (with all the directions decided) are appended to it.
    Returns the final coordinates and the chosen directions.
    """

    start = np.asarray(coords, dtype=float)
    decided: dict[tuple[int, int], float] = {}
    while True:
        met = dict(decided)
        result, _ = push_out(start, boxes, N=N, margin=margin, max_steps=max_steps, directions=met)
        undecided = [key for key in met if key not in decided]
        if not undecided:
            if trace is not None:
                push_out(start, boxes, N=N, margin=margin, max_steps=max_steps, directions=dict(decided), trace=trace)
            return result, decided

        key = undecided[0]
        candidates = []
        for direction in (1.0, -1.0):
            candidate, _ = push_out(start, boxes, N=N, margin=margin, max_steps=max_steps, directions={**decided, key: direction})
            candidates.append((path_score(candidate, boxes, N, margin), direction))
        decided[key] = min(candidates)[1]


class Args(BaseModel):
    path: Path
    params: PathParams
    samples: PositiveInt
    margin: NonNegativeFloat
    steps: PositiveInt
    clusters: bool


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Push a Bezier path out of the boxes of a scenario.")

    parser.add_argument("-p", "--path", help="Path to scenario file. Should contain the coordinates for each box.", required=True)
    parser.add_argument("-x", "--params", help="Initial 8 free coordinates (default: the straight line).", nargs="+", type=float, default=STRAIGHT_LINE)
    parser.add_argument("-n", "--samples", help="Resolution N for the penalty.", default=1000, type=int)
    parser.add_argument("-m", "--margin", help="Size of the safety margin to use.", default=0.1, type=float)
    parser.add_argument("-s", "--steps", help="Maximum number of push steps.", default=50, type=int)
    parser.add_argument(
        "--clusters", action=argparse.BooleanOptionalAction, default=True,
        help="Push out of clusters of connected boxes (default), or box by box with --no-clusters.",
    )

    raw = parser.parse_args()
    args = Args(path=raw.path, params=PathParams(coords=raw.params), samples=raw.samples, margin=raw.margin, steps=raw.steps, clusters=raw.clusters)

    boxes = Scenario.from_csv(args.path).as_array()
    start = np.array(args.params.coords)
    result, steps = push_out(start, boxes, N=args.samples, margin=args.margin, max_steps=args.steps, clusters=args.clusters)

    for label, coords in (("before", start), ("after", result)):
        params = PathParams(coords=coords.tolist())
        print(
            f"{label:6s} length {path_length(params, N=args.samples):.6f}  "
            f"penalty {penalty(params, boxes, N=args.samples, margin=args.margin):.3e}"
        )
    print(f"steps  {steps}")
    print(f"params {' '.join(f'{c:.6f}' for c in result)}")
