"""Comparison of DE with and without the push-out.

Three methods, each run with three DE settings and several seeds:

    plain DE          random initial population, no push-out
    push-out repair   straight line plus noise start; every trial pushed out before the selection
    push-out seeding  straight line plus noise, pushed out, as initial population; then regular DE

For every scenario it writes to report/figures/pushout/scenarioN/:
    runs.json        every run (resumable: runs already in it are not repeated)
    table.md         results per DE setting and method, colored by validity
    convergence.png  median gap to the best length against function evaluations, per DE setting
    best_paths.png   the best path of each method

Usage:
    python pushout_comparison.py
    python pushout_comparison.py --scenarios 3 --seeds 3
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

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from differential_evolution import (  # noqa: E402
    VALIDATION_MARGIN, VALIDATION_SAMPLES, DEConfig, best_index, differential_evolution, evaluate,
)
from parameter_study import RunSummary, convergence, reference_length, row  # noqa: E402
from pathviz import control_points, plot_scene  # noqa: E402
from penalty import Scenario  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent

METHODS: dict[str, dict] = {
    "plain DE": {},
    "push-out repair": {"push_init": 1.0, "seed_push": False, "repair_rate": 1.0, "push_patience": 40, "push_min_improvement": 0.001},
    "push-out seeding": {"push_init": 1.0},
}
SETTINGS: dict[str, dict] = {
    "rand, NP 80": {},
    "best, NP 80": {"strategy": "best"},
    "best, NP 160": {"strategy": "best", "population_size": 160},
}


def key(setting: str, method: str) -> str:
    return f"{setting} | {method}"


def run_all(boxes: np.ndarray, seeds: int, path: Path) -> list[RunSummary]:
    runs = [RunSummary.model_validate(run) for run in json.loads(path.read_text())] if path.exists() else []
    done = {(run.setting, run.seed) for run in runs}
    # Cheap methods first, so their results are available early
    for method in ("plain DE", "push-out seeding", "push-out repair"):
        for setting, update in SETTINGS.items():
            for seed in range(1, seeds + 1):
                if (key(setting, method), seed) in done:
                    continue
                config = DEConfig(**{**METHODS[method], **update, "seed": seed})
                start = time.perf_counter()
                result = differential_evolution(boxes, config, verbose=False)
                seconds = time.perf_counter() - start
                validation = evaluate(np.array(result.best), boxes, VALIDATION_SAMPLES, VALIDATION_MARGIN)
                generation, evaluations = convergence(result)
                runs.append(RunSummary(
                    setting=key(setting, method), seed=seed, best=result.best, length=validation.length,
                    penalty=validation.penalty, valid=validation.feasible, seconds=seconds,
                    evaluations=result.history[-1].evaluations, convergence_generation=generation,
                    convergence_evaluations=evaluations,
                    best_lengths=[stats.best_length if stats.best_penalty == 0.0 else None for stats in result.history],
                    history_evaluations=[stats.evaluations for stats in result.history],
                ))
                path.write_text(json.dumps([run.model_dump() for run in runs]))
                print(f"  {key(setting, method):34s} seed {seed}: length {validation.length:9.4f} valid {validation.feasible}  {seconds:6.1f} s", flush=True)
    return runs


def table(runs: list[RunSummary]) -> str:
    rows = [
        "| DE setting | Method | Valid runs | Best length | Median length | Worst length | Median evaluations to converge | Evaluations per run | Time per run |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for setting in SETTINGS:
        for method in METHODS:
            runs_of = [run for run in runs if run.setting == key(setting, method)]
            if not runs_of:
                continue
            valid = [run.length for run in runs_of if run.valid]
            converged = [run.convergence_evaluations for run in runs_of if run.convergence_evaluations is not None]
            rows.append(row([
                setting, method, f"{len(valid)}/{len(runs_of)}",
                *([f"{min(valid):.4f}", f"{np.median(valid):.4f}", f"{max(valid):.4f}"] if valid else ["–", "–", "–"]),
                str(int(np.median(converged))) if converged else "–", str(int(np.median([run.evaluations for run in runs_of]))),
                f"{np.mean([run.seconds for run in runs_of]):.1f} s",
            ], len(valid), len(runs_of)))
    return "\n".join(rows)


def convergence_figure(scenario: int, runs: list[RunSummary], out: Path):
    reference = reference_length(runs)
    fig, axes = plt.subplots(1, len(SETTINGS), figsize=(5.5 * len(SETTINGS), 4.5), sharey=True)
    for ax, setting in zip(axes, SETTINGS):
        for index, method in enumerate(METHODS):
            runs_of = [run for run in runs if run.setting == key(setting, method)]
            if not runs_of:
                continue
            curves = np.array([[np.nan if length is None else length for length in run.best_lengths] for run in runs_of])
            # The repair runs make a different number of evaluations per generation in every seed: median over the seeds
            evaluations = np.median(np.array([run.history_evaluations for run in runs_of]), axis=0)
            gap = np.full(curves.shape[1], np.nan)
            available = ~np.isnan(curves).all(axis=0)
            gap[available] = np.nanmedian((curves[:, available] - reference) / reference, axis=0)
            ax.semilogy(evaluations, np.maximum(gap, 1e-6), label=method, color=f"C{index}", lw=1.6)
        ax.set_xscale("log")
        ax.set_title(f"DE setting: {setting}, F 0.7, CR 0.9", fontsize=10)
        ax.set_xlabel("function evaluations (log scale)")
        ax.grid(alpha=0.3, which="both")
        ax.legend(fontsize=8)
    axes[0].set_ylabel("median relative gap to the best length")
    fig.suptitle(f"scenario {scenario}: with and without the push-out", fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "convergence.png", dpi=110)
    plt.close(fig)


def best_paths_figure(scenario: int, boxes: np.ndarray, runs: list[RunSummary], out: Path):
    fig, axes = plt.subplots(1, len(METHODS), figsize=(5.5 * len(METHODS), 5), sharex=True, sharey=True)
    for ax, method in zip(axes, METHODS):
        runs_of = [run for run in runs if run.setting.endswith(f"| {method}")]
        if not runs_of:
            ax.set_axis_off()
            continue
        best = runs_of[best_index(np.array([run.length for run in runs_of]), np.array([run.penalty for run in runs_of]))]
        plot_scene(boxes, control_points(best.best), ax=ax, margin=VALIDATION_MARGIN)
        ax.get_legend().remove()
        ax.set_title(
            f"{method}: {best.setting.split(' | ')[0]}, seed {best.seed}\n"
            f"length {best.length:.4f}, {'valid' if best.valid else 'NOT valid'}", fontsize=9,
        )
    fig.suptitle(f"scenario {scenario}: best path of each method (validated with N = 10^6, margin {VALIDATION_MARGIN})", fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "best_paths.png", dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare DE with and without the push-out.")
    parser.add_argument("--scenarios", nargs="+", type=int, default=[1, 2, 3])
    parser.add_argument("--seeds", help="Runs per DE setting and method.", default=5, type=int)
    raw = parser.parse_args()

    for scenario in raw.scenarios:
        boxes = Scenario.from_csv(ROOT / "scenarios" / f"scenario{scenario}.csv").as_array()
        out = ROOT / "report" / "figures" / "pushout" / f"scenario{scenario}"
        out.mkdir(parents=True, exist_ok=True)
        print(f"scenario {scenario}", flush=True)
        runs = run_all(boxes, raw.seeds, out / "runs.json")
        (out / "table.md").write_text(table(runs) + "\n")
        convergence_figure(scenario, runs, out)
        best_paths_figure(scenario, boxes, runs, out)
        print(table(runs), flush=True)
