"""Design choices of the push-out: clusters of boxes and straight line start.

Each choice is switched off in turn on the best method (push-out seeding, strategy best, NP 80):

    clusters, straight line start   the method itself
    box by box                      the push-out pushes out of each box separately
    random start                    the seeded curves start at random instead of near the straight line
    plain DE                        no push-out at all, as a reference

Two measurements for every scenario, written to report/figures/design/scenarioN/:
    pushout.md   the push-out alone on 60 starting curves: how many it repairs and how long they are
    table.md     DE with each variant, several seeds (runs.json is resumable)

Usage:
    python design_choices.py
    python design_choices.py --scenarios 3 --seeds 3
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from differential_evolution import (  # noqa: E402
    VALIDATION_MARGIN, VALIDATION_SAMPLES, DEConfig, differential_evolution, evaluate, init_bounds,
)
from parameter_study import RunSummary, convergence, row  # noqa: E402
from path_length import PathParams, path_length  # noqa: E402
from penalty import Scenario, penalty  # noqa: E402
from push_out import STRAIGHT_LINE, push_out  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
BASE = DEConfig(push_init=1.0, strategy="best")  # the best method of section 2.2
CURVES = 60  # starting curves for the push-out alone

VARIANTS: dict[str, dict] = {
    "clusters, straight line start (the method)": {},
    "box by box": {"push_clusters": False},
    "random start": {"seed_start": "random"},
    "plain DE (no push-out)": {"push_init": 0.0},
}

# Push-out alone: (label, start, clusters)
PUSHOUT_CASES = [
    ("straight line start, clusters", "line", True),
    ("straight line start, box by box", "line", False),
    ("random start, clusters", "random", True),
]


def pushout_alone(boxes: np.ndarray) -> str:
    """Table of the push-out alone, from the same starting curves as the seeding of the DE runs."""

    margin, samples, steps = BASE.margin, BASE.samples, BASE.push_steps
    lower, upper = init_bounds(boxes)
    rows = [
        "| Push-out | Repaired | Median length of the repaired | Mean push steps | Time per curve |",
        "| --- | --- | --- | --- | --- |",
    ]
    for label, start, clusters in PUSHOUT_CASES:
        rng = np.random.default_rng(0)
        repaired, used = [], []
        begin = time.perf_counter()
        for _ in range(CURVES):
            curve = np.array(STRAIGHT_LINE) + rng.normal(0.0, BASE.push_noise, 8) if start == "line" else rng.uniform(lower, upper)
            result, taken = push_out(curve, boxes, N=samples, margin=margin, max_steps=steps, clusters=clusters)
            used.append(taken)
            params = PathParams(coords=result.tolist())
            if penalty(params, boxes, N=samples, margin=margin) == 0.0:
                repaired.append(path_length(params, N=samples))
        seconds = (time.perf_counter() - begin) / CURVES
        rows.append(row([
            label, f"{len(repaired)}/{CURVES}", f"{np.median(repaired):.3f}" if repaired else "–",
            f"{np.mean(used):.0f}", f"{seconds * 1000:.0f} ms",
        ], len(repaired), CURVES))
        print(f"  push-out alone, {label}: {len(repaired)}/{CURVES}", flush=True)
    return "\n".join(rows)


def run_all(boxes: np.ndarray, seeds: int, path: Path) -> list[RunSummary]:
    runs = [RunSummary.model_validate(run) for run in json.loads(path.read_text())] if path.exists() else []
    done = {(run.setting, run.seed) for run in runs}
    for variant, update in VARIANTS.items():
        for seed in range(1, seeds + 1):
            if (variant, seed) in done:
                continue
            start = time.perf_counter()
            result = differential_evolution(boxes, BASE.model_copy(update={**update, "seed": seed}), verbose=False)
            seconds = time.perf_counter() - start
            validation = evaluate(np.array(result.best), boxes, VALIDATION_SAMPLES, VALIDATION_MARGIN)
            generation, evaluations = convergence(result)
            runs.append(RunSummary(
                setting=variant, seed=seed, best=result.best, length=validation.length, penalty=validation.penalty,
                valid=validation.feasible, seconds=seconds, evaluations=result.history[-1].evaluations,
                convergence_generation=generation, convergence_evaluations=evaluations,
                best_lengths=[stats.best_length if stats.best_penalty == 0.0 else None for stats in result.history],
                history_evaluations=[stats.evaluations for stats in result.history],
            ))
            path.write_text(json.dumps([run.model_dump() for run in runs]))
            print(f"  {variant:44s} seed {seed}: length {validation.length:9.4f} valid {validation.feasible}  {seconds:6.1f} s", flush=True)
    return runs


def table(runs: list[RunSummary]) -> str:
    rows = [
        "| Variant | Valid runs | Best length | Median length | Worst length | Median evaluations to converge | Evaluations per run | Time per run |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for variant in VARIANTS:
        runs_of = [run for run in runs if run.setting == variant]
        valid = [run.length for run in runs_of if run.valid]
        converged = [run.convergence_evaluations for run in runs_of if run.convergence_evaluations is not None]
        rows.append(row([
            variant, f"{len(valid)}/{len(runs_of)}",
            *([f"{min(valid):.4f}", f"{np.median(valid):.4f}", f"{max(valid):.4f}"] if valid else ["–", "–", "–"]),
            str(int(np.median(converged))) if converged else "–", str(int(np.median([run.evaluations for run in runs_of]))),
            f"{np.mean([run.seconds for run in runs_of]):.1f} s",
        ], len(valid), len(runs_of)))
    return "\n".join(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Design choices of the push-out: clusters and straight line start.")
    parser.add_argument("--scenarios", nargs="+", type=int, default=[1, 2, 3])
    parser.add_argument("--seeds", help="DE runs per variant.", default=5, type=int)
    raw = parser.parse_args()

    for scenario in raw.scenarios:
        boxes = Scenario.from_csv(ROOT / "scenarios" / f"scenario{scenario}.csv").as_array()
        out = ROOT / "report" / "figures" / "design" / f"scenario{scenario}"
        out.mkdir(parents=True, exist_ok=True)
        print(f"scenario {scenario}", flush=True)
        (out / "pushout.md").write_text(pushout_alone(boxes) + "\n")
        runs = run_all(boxes, raw.seeds, out / "runs.json")
        (out / "table.md").write_text(table(runs) + "\n")
        print((out / "pushout.md").read_text() + "\n" + (out / "table.md").read_text(), flush=True)
