"""DE parameter study: the influence of each parameter on the result and the convergence.

Each parameter is varied around the baseline (NP 80, F 0.7, CR 0.9, strategy rand), one at a
time, and every setting is run with several seeds. The baseline follows common recommendations
for DE: DE/rand/1/bin, NP = 10 x the number of variables, CR = 0.9 for interacting variables, and
F = 0.7 within the usual range 0.4-1.0. The combinations in COMBINATIONS are run too. The
variants of DE that can be studied:

    random        plain DE: random initial population, no push-out
    random-best   plain DE with strategy best as the baseline (the other parameters as above)
    repair        DE with push-out repair: straight line plus noise start, every trial pushed out

For every scenario it writes to report/figures/<variant>/scenarioN/:
    runs.json                every run (resumable: runs already in it are not repeated)
    table.md                 results per parameter and value
    convergence_<param>.png  median gap to the best length against function evaluations
    tendencies.png           final length and evaluations to converge against each parameter value
    best_path.png            the best path found in all the runs

Usage:
    python parameter_study.py --variant random
    python parameter_study.py --variant random-best
    python parameter_study.py --variant repair --scenarios 3 --seeds 3
"""

import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from pydantic import BaseModel  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from differential_evolution import (  # noqa: E402
    VALIDATION_MARGIN, VALIDATION_SAMPLES, DEConfig, DEResult, best_index, differential_evolution, evaluate,
)
from pathviz import control_points, plot_scene  # noqa: E402
from penalty import Scenario  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
CONVERGENCE_TOLERANCE = 1e-3  # converged when the best length is within 0.1% of the run's final one

VARIANTS: dict[str, DEConfig] = {
    "random": DEConfig(),
    "random-best": DEConfig(strategy="best"),
    "repair": DEConfig(push_init=1.0, seed_push=False, repair_rate=1.0, push_patience=40, push_min_improvement=0.001),
}

# Values of each parameter: (name, field of DEConfig, short name, values)
VALUES: list[tuple[str, str, str, list]] = [
    ("F (scale factor)", "scale_factor", "F", [0.5, 0.7, 0.9]),
    ("CR (crossover rate)", "crossover_rate", "CR", [0.3, 0.5, 0.7, 0.9]),
    ("NP (population size)", "population_size", "NP", [40, 80, 160]),
    ("strategy", "strategy", "strategy", ["rand", "best"]),
]
FILE_NAMES = {name: short for name, _, short, _ in VALUES}

# Combinations of the best values, checked after the one-at-a-time study
COMBINATIONS: dict[str, list[tuple[str, dict]]] = {
    "random": [("strategy best + F 0.5", {"strategy": "best", "scale_factor": 0.5})],
}


def parameters(base: DEConfig) -> dict[str, list[tuple[str, dict]]]:
    """Values of each parameter as (label, update of the baseline); the baseline value has an empty update."""

    return {
        name: [(str(value), {} if value == getattr(base, field) else {field: value}) for value in values]
        for name, field, _, values in VALUES
    }


def others(parameter: str, base: DEConfig) -> str:
    """Baseline values of the parameters that are not varied, e.g. "NP 80, F 0.7, strategy rand"."""

    return ", ".join(f"{short} {getattr(base, field)}" for name, field, short, _ in VALUES if name != parameter)


class RunSummary(BaseModel):
    setting: str  # key of the update, e.g. "baseline" or "scale_factor=0.5"
    seed: int
    best: list[float]
    length: float  # validated
    penalty: float  # validated
    valid: bool
    seconds: float
    evaluations: int
    convergence_generation: int | None  # None if the run is not feasible at the end
    convergence_evaluations: int | None
    best_lengths: list[float | None]  # best feasible length per generation (None while infeasible)
    history_evaluations: list[int]  # function evaluations at the end of every generation


def setting_key(update: dict) -> str:
    return ", ".join(f"{name}={value}" for name, value in sorted(update.items())) or "baseline"


def convergence(result: DEResult) -> tuple[int | None, int | None]:
    final = result.history[-1]
    if final.best_penalty > 0.0:
        return None, None
    for stats in result.history:
        if stats.best_penalty == 0.0 and stats.best_length <= final.best_length * (1 + CONVERGENCE_TOLERANCE):
            return stats.generation, stats.evaluations
    return None, None


def run_all(boxes: np.ndarray, base: DEConfig, seeds: int, path: Path, combinations: list[tuple[str, dict]]) -> list[RunSummary]:
    """Runs every setting and seed not already stored in `path`, saving after every run."""

    runs = [RunSummary.model_validate(run) for run in json.loads(path.read_text())] if path.exists() else []
    done = {(run.setting, run.seed) for run in runs}
    updates = {setting_key(update): update for values in parameters(base).values() for _, update in values}
    updates.update({setting_key(update): update for _, update in combinations})

    for key, update in updates.items():
        for seed in range(1, seeds + 1):
            if (key, seed) in done:
                continue
            start = time.perf_counter()
            result = differential_evolution(boxes, base.model_copy(update={**update, "seed": seed}), verbose=False)
            seconds = time.perf_counter() - start
            validation = evaluate(np.array(result.best), boxes, VALIDATION_SAMPLES, VALIDATION_MARGIN)
            generation, evaluations = convergence(result)
            runs.append(RunSummary(
                setting=key, seed=seed, best=result.best, length=validation.length, penalty=validation.penalty,
                valid=validation.feasible, seconds=seconds, evaluations=result.history[-1].evaluations,
                convergence_generation=generation, convergence_evaluations=evaluations,
                best_lengths=[stats.best_length if stats.best_penalty == 0.0 else None for stats in result.history],
                history_evaluations=[stats.evaluations for stats in result.history],
            ))
            path.write_text(json.dumps([run.model_dump() for run in runs]))
            print(f"  {key:22s} seed {seed}: length {validation.length:9.4f} valid {validation.feasible}  {seconds:6.1f} s", flush=True)
    return runs


def group(runs: list[RunSummary], update: dict) -> list[RunSummary]:
    key = setting_key(update)
    return [run for run in runs if run.setting == key]


def colored(cell: str, color: str) -> str:
    """Colored text in Markdown (as LaTeX, which renders both on GitHub and in the VS Code preview)."""

    return "$\\color{" + color + "}{\\text{" + cell.replace("%", "\\%") + "}}$"


def row(cells: list[str], valid: int, total: int) -> str:
    """Markdown table row, colored by validity: red if no run is valid, yellow if only some are."""

    color = "red" if valid == 0 else "goldenrod" if valid < total else None
    return "| " + " | ".join(colored(cell, color) if color else cell for cell in cells) + " |"


def table(runs: list[RunSummary], base: DEConfig, combinations: list[tuple[str, dict]]) -> str:
    rows = [
        "| Parameter | Value | Valid runs | Best length | Median length | Worst length | Median evaluations to converge | Evaluations per run | Time per run |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for parameter, values in parameters(base).items():
        for label, update in values:
            runs_of = group(runs, update)
            valid = [run.length for run in runs_of if run.valid]
            converged = [run.convergence_evaluations for run in runs_of if run.convergence_evaluations is not None]
            rows.append(row([
                parameter, f"{label}{' (baseline)' if not update else ''}", f"{len(valid)}/{len(runs_of)}",
                *([f"{min(valid):.4f}", f"{np.median(valid):.4f}", f"{max(valid):.4f}"] if valid else ["–", "–", "–"]),
                str(int(np.median(converged))) if converged else "–", str(int(np.median([run.evaluations for run in runs_of]))),
                f"{np.mean([run.seconds for run in runs_of]):.1f} s",
            ], len(valid), len(runs_of)))
    for label, update in combinations:
        runs_of = group(runs, update)
        if not runs_of:
            continue
        valid = [run.length for run in runs_of if run.valid]
        converged = [run.convergence_evaluations for run in runs_of if run.convergence_evaluations is not None]
        rows.append(row([
            "combination", label, f"{len(valid)}/{len(runs_of)}",
            *([f"{min(valid):.4f}", f"{np.median(valid):.4f}", f"{max(valid):.4f}"] if valid else ["–", "–", "–"]),
            str(int(np.median(converged))) if converged else "–", str(int(np.median([run.evaluations for run in runs_of]))),
            f"{np.mean([run.seconds for run in runs_of]):.1f} s",
        ], len(valid), len(runs_of)))
    return "\n".join(rows)


def reference_length(runs: list[RunSummary]) -> float:
    """Shortest valid path of all the runs or, if no run is valid, the shortest final path."""

    valid = [run.length for run in runs if run.valid]
    return min(valid) if valid else min(run.length for run in runs)


def draw_convergence(ax, runs: list[RunSummary], values: list[tuple[str, dict]], reference: float):
    """Median gap to the reference length against the function evaluations, one line per value of a parameter."""

    for index, (label, update) in enumerate(values):
        runs_of = group(runs, update)
        curves = np.array([[np.nan if length is None else length for length in run.best_lengths] for run in runs_of])
        evaluations = np.median(np.array([run.history_evaluations for run in runs_of]), axis=0)
        gap = np.full(curves.shape[1], np.nan)
        available = ~np.isnan(curves).all(axis=0)
        gap[available] = np.nanmedian((curves[:, available] - reference) / reference, axis=0)
        ax.semilogy(evaluations, np.maximum(gap, 1e-6), label=f"{label}{' (baseline)' if not update else ''}", color=f"C{index}", lw=1.6)
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8)


def convergence_figures(scenario: int, variant: str, runs: list[RunSummary], out: Path, base: DEConfig):
    """One figure per parameter (convergence_<param>.png) and all of them together (convergence_all.png)."""

    reference = reference_length(runs)
    for parameter, values in parameters(base).items():
        fig, ax = plt.subplots(figsize=(8, 4.5))
        draw_convergence(ax, runs, values, reference)
        ax.set_xlabel("function evaluations (median over the seeds)")
        ax.set_ylabel("median relative gap to the best length")
        ax.set_title(f"scenario {scenario} ({variant}): {parameter}\nother parameters: {others(parameter, base)}", fontsize=10)
        fig.tight_layout()
        fig.savefig(out / f"convergence_{FILE_NAMES[parameter]}.png", dpi=110)
        plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5), sharey=True)
    for ax, (parameter, values) in zip(axes.ravel(), parameters(base).items()):
        draw_convergence(ax, runs, values, reference)
        ax.set_title(f"{parameter} (others: {others(parameter, base)})", fontsize=10)
    for ax in axes[1]:
        ax.set_xlabel("function evaluations (median over the seeds)")
    for ax in axes[:, 0]:
        ax.set_ylabel("median relative gap\nto the best length")
    fig.suptitle(f"scenario {scenario} ({variant}): convergence per parameter", fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "convergence_all.png", dpi=100)
    plt.close(fig)


def tendencies_figure(scenario: int, variant: str, runs: list[RunSummary], out: Path, base: DEConfig):
    """Final length (median and range of the valid runs) and evaluations to converge against each parameter value."""

    fig, axes = plt.subplots(2, len(VALUES), figsize=(4 * len(VALUES), 6.5), sharey="row")
    for column, (parameter, values) in enumerate(parameters(base).items()):
        labels = [label for label, _ in values]
        positions = np.arange(len(values))
        lengths = [[run.length for run in group(runs, update) if run.valid] for _, update in values]
        converged = [
            [run.convergence_evaluations for run in group(runs, update) if run.convergence_evaluations is not None]
            for _, update in values
        ]
        for position, valid in zip(positions, lengths):
            if valid:
                axes[0, column].errorbar(
                    position, np.median(valid), yerr=[[np.median(valid) - min(valid)], [max(valid) - np.median(valid)]],
                    fmt="o", color="C0", capsize=4,
                )
            axes[0, column].annotate(f"{len(valid)}/{len(group(runs, values[position][1]))}", (position, 1.0),
                                     xycoords=("data", "axes fraction"), ha="center", va="top", fontsize=8)
        for position, evaluations in zip(positions, converged):
            if evaluations:
                axes[1, column].plot(position, np.median(evaluations), "s", color="C1")
        for row in (0, 1):
            axes[row, column].set_xticks(positions, labels)
            axes[row, column].set_xlim(-0.5, len(values) - 0.5)
            axes[row, column].grid(alpha=0.3)
        axes[1, column].set_xlabel(f"{parameter}\n(others: {others(parameter, base)})", fontsize=9)
    axes[0, 0].set_ylabel("final length (valid runs)\nmedian, min–max")
    axes[1, 0].set_ylabel("median evaluations\nto converge")
    fig.suptitle(f"scenario {scenario} ({variant}): tendencies per parameter (top labels: valid runs)", fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "tendencies.png", dpi=110)
    plt.close(fig)


def best_path_figure(scenario: int, variant: str, boxes: np.ndarray, runs: list[RunSummary], out: Path):
    """The best path of all the runs (by Deb's rules on the validated values)."""

    lengths = np.array([run.length for run in runs])
    penalties = np.array([run.penalty for run in runs])
    best = runs[best_index(lengths, penalties)]
    fig, ax = plt.subplots(figsize=(9, 7))
    plot_scene(boxes, control_points(best.best), ax=ax, margin=VALIDATION_MARGIN)
    ax.set_title(
        f"scenario {scenario} ({variant}): best path, {best.setting}, seed {best.seed}\n"
        f"length {best.length:.4f}, penalty {best.penalty:.2e} ({'valid' if best.valid else 'NOT valid'} at N = 10^6, margin {VALIDATION_MARGIN})",
        fontsize=10,
    )
    fig.tight_layout()
    fig.savefig(out / "best_path.png", dpi=110)
    plt.close(fig)


def best_paths_overview(variant: str):
    """The best path of all the runs of each scenario, side by side (report/figures/<variant>/best_paths.png)."""

    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2))
    for ax, scenario in zip(axes, (1, 2, 3)):
        path = ROOT / "report" / "figures" / variant / f"scenario{scenario}" / "runs.json"
        if not path.exists():
            ax.set_axis_off()
            continue
        boxes = Scenario.from_csv(ROOT / "scenarios" / f"scenario{scenario}.csv").as_array()
        runs = [RunSummary.model_validate(run) for run in json.loads(path.read_text())]
        best = runs[best_index(np.array([run.length for run in runs]), np.array([run.penalty for run in runs]))]
        plot_scene(boxes, control_points(best.best), ax=ax, margin=VALIDATION_MARGIN)
        ax.get_legend().remove()
        ax.set_title(f"scenario {scenario}: {best.setting}, seed {best.seed}\n"
                     f"length {best.length:.4f}, {'valid' if best.valid else 'NOT valid'}", fontsize=9)
    fig.suptitle(f"best path of all the runs ({variant}), validated with N = 10^6 and margin {VALIDATION_MARGIN}", fontsize=11)
    fig.tight_layout()
    fig.savefig(ROOT / "report" / "figures" / variant / "best_paths.png", dpi=100)
    plt.close(fig)


def convergence_statistics(scenarios: tuple[int, ...] = (1, 2)) -> str:
    """Table of the evaluations to converge per parameter value: mean ± standard deviation over the runs.

    Only the runs that end with a valid path are counted, so that the long detours do not distort the
    numbers; scenario 3 is left out because most plain DE runs there do not end with a valid path.
    """

    studies = [("random", "rand"), ("random-best", "best")]
    data = {
        (variant, scenario): [RunSummary.model_validate(run) for run in json.loads(
            (ROOT / "report" / "figures" / variant / f"scenario{scenario}" / "runs.json").read_text())]
        for variant, _ in studies for scenario in scenarios
    }
    columns = [(variant, scenario) for variant, _ in studies for scenario in scenarios]
    header = " | ".join(f"Scenario {scenario}, baseline {label}" for variant, label in studies for scenario in scenarios)
    rows = [f"| Parameter | Value | {header} |", "| --- | --- | " + " | ".join("---" for _ in columns) + " |"]
    for name, field, _, values in VALUES:
        for value in values:
            cells = []
            for variant, scenario in columns:
                base = VARIANTS[variant]
                update = {} if value == getattr(base, field) else {field: value}
                evaluations = [run.convergence_evaluations for run in group(data[(variant, scenario)], update)
                               if run.valid and run.convergence_evaluations is not None]
                if len(evaluations) >= 2:
                    cells.append(f"{np.mean(evaluations):,.0f} ± {np.std(evaluations, ddof=1):,.0f} ({len(evaluations)})".replace(",", " "))
                elif evaluations:
                    cells.append(f"{evaluations[0]:,.0f} (1)".replace(",", " "))
                else:
                    cells.append("–")
            rows.append(f"| {name} | {value} | " + " | ".join(cells) + " |")
    return "\n".join(rows)


def redraw(scenario: int, variant: str, boxes: np.ndarray, runs: list[RunSummary], out: Path):
    base, combinations = VARIANTS[variant], COMBINATIONS.get(variant, [])
    (out / "table.md").write_text(table(runs, base, combinations) + "\n")
    convergence_figures(scenario, variant, runs, out, base)
    tendencies_figure(scenario, variant, runs, out, base)
    best_path_figure(scenario, variant, boxes, runs, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DE parameter study: one parameter at a time around the baseline.")
    parser.add_argument("--variant", choices=list(VARIANTS), default="random")
    parser.add_argument("--scenarios", nargs="+", type=int, default=[1, 2, 3])
    parser.add_argument("--seeds", help="Runs per setting.", default=5, type=int)
    parser.add_argument(
        "--statistics", action="store_true",
        help="Only write report/figures/convergence_statistics.md from the saved runs of both plain DE studies.",
    )
    raw = parser.parse_args()

    if raw.statistics:
        path = ROOT / "report" / "figures" / "convergence_statistics.md"
        path.write_text(convergence_statistics() + "\n")
        print(path.read_text())
        sys.exit()

    for scenario in raw.scenarios:
        boxes = Scenario.from_csv(ROOT / "scenarios" / f"scenario{scenario}.csv").as_array()
        out = ROOT / "report" / "figures" / raw.variant / f"scenario{scenario}"
        out.mkdir(parents=True, exist_ok=True)
        print(f"scenario {scenario} ({raw.variant})", flush=True)

        runs = run_all(boxes, VARIANTS[raw.variant], raw.seeds, out / "runs.json", COMBINATIONS.get(raw.variant, []))
        redraw(scenario, raw.variant, boxes, runs, out)
        print((out / "table.md").read_text(), flush=True)
    best_paths_overview(raw.variant)
