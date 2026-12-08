"""Watch Differential Evolution optimize the path, generation by generation.

Runs DE live from a seed and animates it:
    - every individual of the population is drawn as a faint curve
      (green if feasible, red if not)
    - the best individual is drawn in bold, with its control points
    - the bottom plot is the progress curve (best length and penalty)

With --push-init, the push-out of the seeded individuals is shown first, as negative
generations: from the straight line (plus noise) to paths clear of the boxes, then DE starts
at generation 0.

Every generation is stored, so you can go back and forth with the slider or the arrow keys.

Usage:
    python de_driver.py                                   # scenario 1, random seed
    python de_driver.py --seed 1
    python de_driver.py -p ../scenarios/scenario2.csv --seed 1 -g 500 --interval 50
    python de_driver.py -p ../scenarios/scenario3.csv --seed 1 --push-init 1.0 --push-noise 2 --push-steps 200

Keys:
    Space        play / pause
    Right        next generation
    Left         previous generation
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection, PatchCollection
from matplotlib.patches import Rectangle
from matplotlib.widgets import Slider
from pydantic import BaseModel, PositiveInt

from differential_evolution import (
    DEConfig, FloatArray, GenerationState, add_config_arguments, best_index, config_from_arguments, evaluate, evolve,
)
from pathviz import GOAL, START, bezier, control_points
from penalty import Scenario

DEFAULT_SCENARIO = Path(__file__).resolve().parent.parent / "scenarios" / "scenario1.csv"
CURVE_SAMPLES = 200  # resolution used only to draw the curves
FEASIBLE_COLOR = (0.17, 0.63, 0.17, 0.25)
INFEASIBLE_COLOR = (0.84, 0.15, 0.16, 0.18)


class Driver:
    def __init__(self, boxes: FloatArray, config: DEConfig, interval_ms: int, title: str):
        self.boxes = boxes
        self.config = config
        self.generator = evolve(boxes, config)
        self.states: list[GenerationState] = [next(self.generator)]
        # Push-out steps of the seeding, shown as generations -seeding_steps .. -1
        self.seeding = self.states[0].seeding
        self.seeding_steps = len(self.seeding)
        self.seeding_evaluations: dict[int, tuple[FloatArray, FloatArray]] = {}
        self.current = -self.seeding_steps
        self.playing = True
        self.syncing_slider = False

        self.fig = plt.figure(figsize=(12, 9))
        if self.fig.canvas.manager is not None:  # None when there is no window (e.g. saving to a file)
            self.fig.canvas.manager.set_window_title(f"DE driver - {title}")
        grid = self.fig.add_gridspec(3, 1, height_ratios=[4, 1.4, 0.15], hspace=0.35)
        self.ax_scene = self.fig.add_subplot(grid[0])
        self.ax_progress = self.fig.add_subplot(grid[1])
        ax_slider = self.fig.add_subplot(grid[2])

        self.setup_scene(title)
        self.setup_progress()

        self.slider = Slider(ax_slider, "generation", -self.seeding_steps, config.generations, valinit=self.current, valstep=1)
        self.slider.on_changed(self.on_slider)

        self.fig.canvas.mpl_connect("key_press_event", self.on_key)
        self.timer = self.fig.canvas.new_timer(interval=interval_ms)
        self.timer.add_callback(self.on_tick)
        self.timer.start()

        self.show(self.current)

    # ------------------------------------------------------------ setup
    def setup_scene(self, title: str):
        ax = self.ax_scene
        margin = self.config.margin
        ax.add_collection(PatchCollection(
            [Rectangle((x1, y1), x2 - x1, y2 - y1) for x1, x2, y1, y2 in self.boxes],
            facecolors="0.78", edgecolors="0.4", zorder=1,
        ))
        ax.add_collection(PatchCollection(
            [Rectangle((x1 - margin, y1 - margin), x2 - x1 + 2 * margin, y2 - y1 + 2 * margin) for x1, x2, y1, y2 in self.boxes],
            facecolors="none", edgecolors="C1", linestyles="--", linewidths=0.8, zorder=2,
        ))

        self.population_curves = LineCollection([], linewidths=1.0, zorder=3)
        ax.add_collection(self.population_curves)
        (self.best_polygon,) = ax.plot([], [], "o--", color="C0", ms=5, lw=1, alpha=0.7, zorder=4, label="best control points")
        (self.best_curve,) = ax.plot([], [], color="C0", lw=2.5, zorder=5, label="best path (green = feasible)")
        ax.plot(*START, "o", color="C2", ms=10, zorder=6, label="start")
        ax.plot(*GOAL, "s", color="C4", ms=9, zorder=6, label="goal")
        ax.plot([], [], color=FEASIBLE_COLOR[:3], label="feasible individual")
        ax.plot([], [], color=INFEASIBLE_COLOR[:3], label="infeasible individual")

        self.info = ax.text(
            0.01, 0.99, "", transform=ax.transAxes, va="top", family="monospace", zorder=7,
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.9),
        )

        corners = np.vstack([self.boxes[:, [0, 2]], self.boxes[:, [1, 3]], START, GOAL])
        lower, upper = corners.min(axis=0), corners.max(axis=0)
        pad = 0.08 * (upper - lower).max()
        ax.set_xlim(lower[0] - pad, upper[0] + pad)
        ax.set_ylim(lower[1] - pad, upper[1] + pad)
        ax.set_aspect("equal")
        ax.grid(alpha=0.3)
        ax.legend(loc="lower right", fontsize=8, framealpha=0.9)
        config = self.config
        ax.set_title(
            f"{title}   seed {config.seed}, population {config.population_size}, scale_factor {config.scale_factor}, "
            f"crossover_rate {config.crossover_rate}, N {config.samples}, margin {config.margin:.3f}",
            fontsize=9,
        )

    def setup_progress(self):
        ax = self.ax_progress
        (self.length_line,) = ax.plot([], [], color="C0", lw=1.8, label="best feasible length")
        ax.set_xlim(0, self.config.generations)
        ax.set_xlabel("generation")
        ax.set_ylabel("length", color="C0")
        ax.grid(alpha=0.3)

        self.ax_penalty = ax.twinx()
        (self.penalty_line,) = self.ax_penalty.semilogy([], [], color="C3", lw=1.2, label="penalty of the best (while infeasible)")
        self.ax_penalty.set_ylabel("penalty", color="C3")

        self.cursor = ax.axvline(0, color="0.3", lw=1, ls=":")
        ax.legend(handles=[self.length_line, self.penalty_line], loc="upper right", fontsize=8)

    # ------------------------------------------------------------ state
    def compute_until(self, generation: int) -> int:
        """Runs DE until `generation` is available (or the run ends); returns the last available generation."""

        while len(self.states) <= generation:
            state = next(self.generator, None)
            if state is None:
                break
            self.states.append(state)
        return len(self.states) - 1

    def seeding_evaluation(self, step: int) -> tuple[FloatArray, FloatArray]:
        """Lengths and penalties of the population at a push-out step of the seeding (computed once)."""

        if step not in self.seeding_evaluations:
            config = self.config
            evaluations = [evaluate(individual, self.boxes, config.samples, config.margin, config.prune) for individual in self.seeding[step]]
            self.seeding_evaluations[step] = (
                np.array([evaluation.length for evaluation in evaluations]), np.array([evaluation.penalty for evaluation in evaluations]),
            )
        return self.seeding_evaluations[step]

    def show(self, generation: int):
        status = f"{'playing' if self.playing else 'paused'}  (space, left/right, slider)"
        generation = max(generation, -self.seeding_steps)

        if generation < 0:
            self.current = generation
            step = self.seeding_steps + generation
            population = self.seeding[step]
            lengths, penalties = self.seeding_evaluation(step)
            best = best_index(lengths, penalties)
            text = (
                f"seeding     push-out step {step + 1} / {self.seeding_steps}\n"
                f"best length {lengths[best]:.6f}\n"
                f"penalty     {penalties[best]:.3e}\n"
                f"feasible    {int((penalties == 0.0).sum())} / {self.config.population_size}\n"
                f"            (DE starts at generation 0)\n"
                f"{status}"
            )
        else:
            self.current = min(generation, self.compute_until(generation))
            state = self.states[self.current]
            stats = state.stats
            population, penalties, best = state.population, state.penalties, state.best
            text = (
                f"generation  {stats.generation} / {self.config.generations}\n"
                f"best length {stats.best_length:.6f}\n"
                f"penalty     {stats.best_penalty:.3e}\n"
                f"feasible    {stats.feasible_count} / {self.config.population_size}\n"
                f"evaluations {stats.evaluations}\n"
                f"{status}"
            )

        curves = [bezier(control_points(individual), np.linspace(0.0, 1.0, CURVE_SAMPLES)) for individual in population]
        self.population_curves.set_segments(curves)
        self.population_curves.set_colors([FEASIBLE_COLOR if penalty == 0.0 else INFEASIBLE_COLOR for penalty in penalties])

        best_ctrl = control_points(population[best])
        best_curve = bezier(best_ctrl, np.linspace(0.0, 1.0, CURVE_SAMPLES))
        self.best_polygon.set_data(best_ctrl[:, 0], best_ctrl[:, 1])
        self.best_curve.set_data(best_curve[:, 0], best_curve[:, 1])
        self.best_curve.set_color("C2" if penalties[best] == 0.0 else "C3")
        self.info.set_text(text)

        self.update_progress()

        self.syncing_slider = True
        self.slider.set_val(self.current)
        self.syncing_slider = False
        self.fig.canvas.draw_idle()

    def update_progress(self):
        history = [state.stats for state in self.states]
        generations = [stats.generation for stats in history]
        lengths = [stats.best_length if stats.best_penalty == 0.0 else np.nan for stats in history]
        penalties = [stats.best_penalty if stats.best_penalty > 0.0 else np.nan for stats in history]

        self.length_line.set_data(generations, lengths)
        self.penalty_line.set_data(generations, penalties)
        self.cursor.set_xdata([max(self.current, 0), max(self.current, 0)])

        feasible_lengths = [length for length in lengths if not np.isnan(length)]
        if feasible_lengths:
            low, high = min(feasible_lengths), max(feasible_lengths)
            pad = max(0.05 * (high - low), 0.01)
            self.ax_progress.set_ylim(low - pad, high + pad)
        # Hide the penalty axis while there is nothing to plot, otherwise it shows a meaningless default range
        positive_penalties = [penalty for penalty in penalties if not np.isnan(penalty)]
        self.ax_penalty.set_visible(bool(positive_penalties))
        if positive_penalties:
            self.ax_penalty.set_ylim(min(positive_penalties) / 2, max(positive_penalties) * 2)

    # ------------------------------------------------------------ events
    def on_tick(self):
        if not self.playing:
            return
        if self.current >= self.config.generations:
            self.playing = False
        self.show(self.current + 1)

    def on_slider(self, value: float):
        if not self.syncing_slider:
            self.show(int(value))

    def on_key(self, event):
        if event.key == " ":
            self.playing = not self.playing
            self.show(self.current)
        elif event.key == "right":
            self.playing = False
            self.show(self.current + 1)
        elif event.key == "left":
            self.playing = False
            self.show(self.current - 1)


class Args(BaseModel):
    path: Path
    interval: PositiveInt
    config: DEConfig


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Animate Differential Evolution optimizing the path of a scenario.")

    parser.add_argument("-p", "--path", help="Path to scenario file.", default=str(DEFAULT_SCENARIO))
    add_config_arguments(parser)
    parser.add_argument("--interval", help="Milliseconds between generations while playing.", default=100, type=int)

    raw = parser.parse_args()
    args = Args(
        path=raw.path, interval=raw.interval,
        config=config_from_arguments(raw),
    )

    boxes = Scenario.from_csv(args.path).as_array()
    # Keep a reference: matplotlib only holds weak references to the event callbacks
    driver = Driver(boxes, args.config, interval_ms=args.interval, title=args.path.stem)
    plt.show()
