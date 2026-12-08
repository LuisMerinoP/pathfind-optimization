# pathfind-optimization

## Setup

The environment is managed with [uv](https://docs.astral.sh/uv/). From the project root:

```bash
uv sync
```

All commands below are run from the project root with `uv run`, so there is no need to activate the virtual environment.

## Scripts

### `scripts/pathviz.py` — plot a scenario and a path

Draws the obstacles of a scenario and, optionally, the Bezier path. The path is currently the hard-coded solution in the script. The figure is shown in a window and saved as a PNG next to the CSV (e.g. `scenarios/scenario1.png`).

```bash
# Scenario only
uv run python scripts/pathviz.py -p scenarios/scenario1.csv

# Scenario + path + safety margin of 0.25
uv run python scripts/pathviz.py -p scenarios/scenario1.csv -d -m 0.25

# Save the PNG without opening a window
MPLBACKEND=Agg uv run python scripts/pathviz.py -p scenarios/scenario1.csv -d
```

| Option | Description | Default |
| --- | --- | --- |
| `-p`, `--path` | Scenario CSV file | `scenario1.csv` (relative to the current directory, so always pass it) |
| `-d`, `--draw_path` | Also draw the path | off |
| `-m`, `--margin` | Safety margin around each box | `0.0` |

### `scripts/path_length.py` — length of the path

Prints the arc length of the Bezier path using the Riemann sum of Algorithm 1 in the assignment.

```bash
# Hard-coded solution, N = 2000
uv run python scripts/path_length.py

# Custom control points P1..P4 as x1 y1 x2 y2 x3 y3 x4 y4
uv run python scripts/path_length.py -x 2 3 4 -2.5 6.5 2.5 8.5 -1

# Final verification resolution required by the assignment
uv run python scripts/path_length.py -x 2 3 4 -2.5 6.5 2.5 8.5 -1 -n 1000000
```

| Option | Description | Default |
| --- | --- | --- |
| `-x`, `--params` | The 8 free coordinates of P1..P4 | hard-coded solution from `pathviz.py` |
| `-n`, `--samples` | Resolution N of the Riemann sum | `2000` |

It can also be used from Python code in `scripts/`:

```python
from path_length import path_length, PathParams

L = path_length(PathParams(coords=[2, 3, 4, -2.5, 6.5, 2.5, 8.5, -1]), N=2000)
```

### `scripts/penalty.py` — intersections with the scenario

Prints the constraint violation of the Bezier path in a scenario, using the penalty of Algorithm 2 in the assignment. It lists every box the path enters (with its penalty), the total penalty, and whether the path is feasible (penalty 0).

```bash
# Hard-coded solution in scenario 1, N = 2000, margin 0.1
uv run python scripts/penalty.py -p scenarios/scenario1.csv

# Custom control points P1..P4 as x1 y1 x2 y2 x3 y3 x4 y4
uv run python scripts/penalty.py -p scenarios/scenario1.csv -x 2 3 4 -2.5 6.5 2.5 8.5 -1

# Final verification required by the assignment: N = 10^6, margin 0.1
uv run python scripts/penalty.py -p scenarios/scenario1.csv -x 2 3 4 -2.5 6.5 2.5 8.5 -1 -n 1000000 -m 0.1
```

| Option | Description | Default |
| --- | --- | --- |
| `-p`, `--path` | Scenario CSV file (required) | — |
| `-x`, `--params` | The 8 free coordinates of P1..P4 | hard-coded solution from `pathviz.py` |
| `-n`, `--samples` | Resolution N of the Riemann sum | `2000` |
| `-m`, `--margin` | Safety margin epsilon around each box | `0.1` |

It can also be used from Python code in `scripts/`:

```python
from path_length import PathParams
from penalty import Scenario, penalty

boxes = Scenario.from_csv("scenarios/scenario1.csv").as_array()
V = penalty(PathParams(coords=[2, 3, 4, -2.5, 6.5, 2.5, 8.5, -1]), boxes, N=2000, margin=0.1)
```

### `scripts/playground.py` — interactive path playground

Loads a scenario and draws the Bezier path with draggable control points. The length (Algorithm 1) and penalty (Algorithm 2) are updated live while dragging.

- Samples of the curve inside a box (with margin) are drawn as dots, coloured by how deep they are (colour bar on the right).
- Boxes the curve enters are filled in red, darker for a larger penalty.
- The path turns green when it is feasible (penalty 0).

```bash
# Start from the hard-coded solution, N = 2000, margin 0.1
uv run python scripts/playground.py -p scenarios/scenario1.csv

# Custom initial control points, lower resolution and a larger margin
uv run python scripts/playground.py -p scenarios/scenario3.csv -x 2 3 4 -2.5 6.5 2.5 8.5 -1 -n 1000 -m 0.2
```

| Option | Description | Default |
| --- | --- | --- |
| `-p`, `--path` | Scenario CSV file (required) | — |
| `-x`, `--params` | Initial 8 free coordinates of P1..P4 | hard-coded solution from `pathviz.py` |
| `-n`, `--samples` | Resolution N for the length and penalty | `2000` |
| `-m`, `--margin` | Safety margin epsilon around each box | `0.1` |

| Input | Action |
| --- | --- |
| Left mouse drag | Move a control point P1..P4 (P0 and P5 are fixed) |
| `P` | Print the current 8 coordinates, ready to paste after `-x` |
| `R` | Reset to the initial control points |
| `L` | Set the path to the straight line from start to goal |
| `G` | One push-out step (pushes the curve out of the boxes, see `scripts/push_out.py`) |
| `H` | Push out step by step, animated, until feasible (press again to stop) |
| `C` | Toggle push-out by clusters of connected boxes / box by box |

### `scripts/draw_boxes.py` — interactive scenario editor

Opens a window to draw the rectangles of a scenario and save them as CSV.

```bash
# Start empty, save to scenario.csv
uv run python scripts/draw_boxes.py

# Load a scenario and save to the same file
uv run python scripts/draw_boxes.py scenarios/scenario1.csv

# Load one file and save to another
uv run python scripts/draw_boxes.py scenarios/scenario1.csv scenarios/my_scenario.csv
```

| Input | Action |
| --- | --- |
| Left mouse drag | Draw a rectangle |
| Right click | Delete the rectangle under the cursor |
| Middle mouse drag | Pan |
| Wheel | Zoom |
| `S` | Save to the output file |
| `U` | Undo the last rectangle |
| `C` | Clear all rectangles |
| `Q` / `Esc` | Quit |

## Evolutionary algorithms

### `evol-algorithms/differential_evolution.py` — Differential Evolution (DE/rand/1/bin)

Optimizes the 8 free coordinates of P1..P4 with Differential Evolution. Constraints are handled with Deb's feasibility rules (feasible beats infeasible, shorter wins between feasible, lower penalty wins between infeasible). The best solution is validated with N = 10^6 and a margin of 0.1.

```bash
# Default parameters: population 80, F = 0.7, CR = 0.9, 300 generations, N = 1000, margin e^-2
uv run python evol-algorithms/differential_evolution.py -p scenarios/scenario1.csv

# Custom parameters and a fixed seed for reproducible runs
uv run python evol-algorithms/differential_evolution.py -p scenarios/scenario2.csv -g 1000 --pop 80 -F 0.7 --cr 0.9 --seed 1
```

| Option | Description | Default |
| --- | --- | --- |
| `-p`, `--path` | Scenario CSV file (required) | — |
| `--pop` | Population size | `80` |
| `-F` | Scale factor of the mutation | `0.7` |
| `--cr` | Crossover rate | `0.9` |
| `-g`, `--generations` | Number of generations | `300` |
| `-n`, `--samples` | Resolution N during the optimization | `1000` |
| `-m`, `--margin` | Safety margin during the optimization | `e^-2 ≈ 0.135` |
| `--seed` | Random seed | random |
| `--prune` / `--no-prune` | Skip the boxes the curve cannot reach when computing the penalty. Only a speed optimization: the results are identical | `--prune` |
| `-o`, `--out` | Output folder | `evol-algorithms/results/<scenario>` |

The output folder contains `history.csv` (best length, penalty and feasible count per generation), `progress.png` (progress curve), `path.png` (best path) and `best.txt` (the 8 coordinates). To inspect the result in the playground:

```bash
uv run python scripts/playground.py -p scenarios/scenario1.csv -x $(cat evol-algorithms/results/scenario1/best.txt)
```

### `evol-algorithms/de_driver.py` — watch DE in action

Runs Differential Evolution live from a seed and animates it: every individual of the population is drawn as a faint curve (green if feasible, red if not), the best one in bold with its control points, and the progress curve fills in below. Every generation is stored, so you can go back and forth.

```bash
# Scenario 1 (default), reproducible run
uv run python evol-algorithms/de_driver.py --seed 1

# Another scenario, more generations, faster animation
uv run python evol-algorithms/de_driver.py -p scenarios/scenario2.csv --seed 1 -g 500 --interval 50
```

It takes the same DE options as `differential_evolution.py` (`--pop`, `-F`, `--cr`, `-g`, `-n`, `-m`, `--seed`, `--prune` / `--no-prune`), plus `--interval` (milliseconds between generations, default `100`).

| Input | Action |
| --- | --- |
| `Space` | Play / pause |
| `Right` / `Left` | Next / previous generation |
| Slider | Jump to any generation (computes the missing ones) |

## Comparison app

`app/compare_app.py` is a desktop window to compare two DE runs side by side: choose a scenario and the options of case A and case B (method, strategy, NP, F, CR, generations, seed, margin, N, clusters, pruning, or a preset), press "Run both" and watch both runs live. When both finish, a table compares them (validity, validated length, evaluations and time to converge, totals, best control points); the better value of each row is marked with a star. Each case runs in its own process, so their times are comparable.

```bash
uv run python app/compare_app.py
```

To send it to another user, build the zip and send `dist/path-planning-de-comparison-app.zip` (it unzips into a folder with the same name); the user only needs [uv](https://docs.astral.sh/uv/) and runs `run.sh` (Linux / macOS) or `run.bat` (Windows), as explained in its `README.txt`:

```bash
uv run python app/build_zip.py
```
