"""Runs the experiments of the report and writes their figures and tables to report/.

For every scenario:
    - final solution (seed 1, default parameters with push-out seeding): path, progress curve,
      best coordinates and validation (deliverables 2 and 4)
    - intermediate solutions: straight line, after the push-out, and the best path at some
      generations (deliverable 6)
    - parameter comparison: several parameter settings, several seeds each, with the validated
      length, the number of valid runs, the time and the convergence speed (deliverables 3 and 5)

The DE parameter study is in parameter_study.py.

Usage:
    python report_experiments.py                   # everything, all scenarios
    python report_experiments.py --scenarios 1 2   # only some scenarios
    python report_experiments.py --seeds 3         # fewer runs per setting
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
    VALIDATION_MARGIN, VALIDATION_SAMPLES, DEConfig, DEResult, differential_evolution, evaluate, evolve, save_results,
)
from pathviz import bezier, control_points, plot_scene  # noqa: E402
from penalty import Scenario  # noqa: E402
from push_out import STRAIGHT_LINE  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
REPORT = ROOT / "report"
BASE = DEConfig(push_init=1.0, strategy="best")  # the best method (section 2.2): push-out seeding, strategy best, NP 80
SNAPSHOTS = [0, 10, 50, 300]  # generations shown as intermediate solutions
CONVERGENCE_TOLERANCE = 1e-3  # converged when the best length is within 0.1% of the run's final one

SETTINGS: dict[str, dict] = {
    "baseline (NP 80, F 0.7, CR 0.9)": {},
    "F 0.5": {"scale_factor": 0.5},
    "F 0.9": {"scale_factor": 0.9},
    "CR 0.5": {"crossover_rate": 0.5},
    "NP 40": {"population_size": 40},
    "NP 160": {"population_size": 160},
    "no push-out (plain DE)": {"push_init": 0.0},
}


class RunSummary(BaseModel):
    setting: str
    seed: int
    length: float  # validated
    valid: bool
    seconds: float
    convergence_generation: int | None  # None if the run never became feasible
    best_lengths: list[float | None]  # best feasible length per generation (None while infeasible)


def convergence_generation(result: DEResult) -> int | None:
    final = result.history[-1]
    if final.best_penalty > 0.0:
        return None
    for stats in result.history:
        if stats.best_penalty == 0.0 and stats.best_length <= final.best_length * (1 + CONVERGENCE_TOLERANCE):
            return stats.generation
    return None


def final_solution(scenario: int, boxes: np.ndarray, out: Path) -> dict:
    """Deliverables 2 and 4: the solution of seed 1 with the base method, its path and progress curve."""

    config = BASE.model_copy(update={"seed": 1})
    result = differential_evolution(boxes, config, verbose=False)
    validation = evaluate(np.array(result.best), boxes, VALIDATION_SAMPLES, VALIDATION_MARGIN)
    save_results(result, validation, boxes, out, title=f"scenario {scenario}")
    return {
        "best": result.best, "length": validation.length, "penalty": validation.penalty,
        "valid": validation.feasible, "seconds": result.seconds,
    }


def intermediate_solutions(scenario: int, boxes: np.ndarray, out: Path):
    """Deliverable 6: straight line, push-out result and best path at some generations, side by side."""

    config = BASE.model_copy(update={"seed": 1})
    states = {state.stats.generation: state for state in evolve(boxes, config) if state.stats.generation in SNAPSHOTS}
    panels = [("straight line", np.array(STRAIGHT_LINE), None)] + [
        (f"generation {generation}" + (" (after push-out)" if generation == 0 else ""),
         state.population[state.best], state.stats)
        for generation, state in sorted(states.items())
    ]

    fig, axes = plt.subplots(1, len(panels), figsize=(4.2 * len(panels), 4.4), sharex=True, sharey=True)
    for ax, (title, coords, stats) in zip(axes, panels):
        plot_scene(boxes, control_points(coords), ax=ax, margin=config.margin)
        ax.get_legend().remove()
        detail = "" if stats is None else f"\nlength {stats.best_length:.3f}, {'feasible' if stats.best_penalty == 0.0 else 'infeasible'}"
        ax.set_title(title + detail, fontsize=9)
        if stats is not None and stats.best_penalty > 0.0:
            ax.lines[-3].set_color("C3")
    fig.suptitle(f"scenario {scenario}: best path at intermediate stages (seed 1)", fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "intermediate.png", dpi=110)
    plt.close(fig)


def parameter_comparison(
    boxes: np.ndarray, seeds: int, base: DEConfig = BASE, settings: dict[str, dict] = SETTINGS
) -> list[RunSummary]:
    """Deliverables 3 and 5: every setting with several seeds."""

    runs = []
    for setting, update in settings.items():
        for seed in range(1, seeds + 1):
            config = base.model_copy(update={**update, "seed": seed})
            start = time.perf_counter()
            result = differential_evolution(boxes, config, verbose=False)
            seconds = time.perf_counter() - start
            validation = evaluate(np.array(result.best), boxes, VALIDATION_SAMPLES, VALIDATION_MARGIN)
            runs.append(RunSummary(
                setting=setting, seed=seed, length=validation.length, valid=validation.feasible, seconds=seconds,
                convergence_generation=convergence_generation(result),
                best_lengths=[stats.best_length if stats.best_penalty == 0.0 else None for stats in result.history],
            ))
            print(f"  {setting:34s} seed {seed}: length {validation.length:9.4f} valid {validation.feasible}  {seconds:5.1f} s", flush=True)
    return runs


def comparison_table(runs: list[RunSummary], settings: dict[str, dict] = SETTINGS) -> str:
    rows = [
        "| Setting | Valid runs | Best length | Median length | Worst length | Median convergence generation | Time per run |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for setting in settings:
        group = [run for run in runs if run.setting == setting]
        valid = [run.length for run in group if run.valid]
        converged = [run.convergence_generation for run in group if run.convergence_generation is not None]
        rows.append(
            f"| {setting} | {len(valid)}/{len(group)} | "
            + (f"{min(valid):.4f} | {np.median(valid):.4f} | {max(valid):.4f}" if valid else "– | – | –")
            + f" | {int(np.median(converged)) if converged else '–'} | {np.mean([run.seconds for run in group]):.1f} s |"
        )
    return "\n".join(rows)


def convergence_figure(scenario: int, runs: list[RunSummary], out: Path, settings: dict[str, dict] = SETTINGS, title: str = ""):
    """Deliverable 5: median gap to the best length found in any run, per generation and setting.

    The reference is the shortest valid path of all the runs or, if no run is valid, the shortest final path.
    """

    valid = [run.length for run in runs if run.valid]
    reference = min(valid) if valid else min(run.length for run in runs)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for index, setting in enumerate(settings):
        curves = np.array([
            [np.nan if length is None else length for length in run.best_lengths] for run in runs if run.setting == setting
        ])
        # Median over the runs that are feasible at each generation (NaN while none is)
        gap = np.full(curves.shape[1], np.nan)
        available = ~np.isnan(curves).all(axis=0)
        gap[available] = np.nanmedian((curves[:, available] - reference) / reference, axis=0)
        if available.any():
            ax.semilogy(np.maximum(gap, 1e-6), label=setting, color=f"C{index}", lw=1.6)
    ax.set_xlabel("generation")
    ax.set_ylabel("median relative gap to the best length")
    ax.set_title(f"scenario {scenario}: convergence per parameter setting{title}", fontsize=10)
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "convergence.png", dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the experiments of the report and write figures and tables to report/.")
    parser.add_argument("--scenarios", nargs="+", type=int, default=[1, 2, 3])
    parser.add_argument("--seeds", help="Runs per parameter setting.", default=5, type=int)
    parser.add_argument(
        "--comparison", action="store_true",
        help="Also run the old parameter comparison (replaced by parameter_study.py and pushout_comparison.py).",
    )
    raw = parser.parse_args()

    for scenario in raw.scenarios:
        boxes = Scenario.from_csv(ROOT / "scenarios" / f"scenario{scenario}.csv").as_array()
        out = REPORT / "figures" / f"scenario{scenario}"
        out.mkdir(parents=True, exist_ok=True)
        print(f"scenario {scenario}", flush=True)

        solution = final_solution(scenario, boxes, out)
        print(f"  final solution: length {solution['length']:.6f} valid {solution['valid']}", flush=True)
        intermediate_solutions(scenario, boxes, out)

        (out / "solution.json").write_text(json.dumps(solution, indent=2))
        if not raw.comparison:
            continue
        runs = parameter_comparison(boxes, raw.seeds)
        (out / "runs.json").write_text(json.dumps([run.model_dump() for run in runs]))
        (out / "comparison.md").write_text(comparison_table(runs) + "\n")
        convergence_figure(scenario, runs, out)
        print(comparison_table(runs), flush=True)
