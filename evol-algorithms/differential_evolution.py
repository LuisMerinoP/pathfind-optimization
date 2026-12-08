"""Differential Evolution (DE/rand/1/bin, or DE/best/1/bin with --strategy best) for the robot path-planning assignment.

Each individual is the vector of the 8 free coordinates P1x, P1y, ..., P4x, P4y of
the degree-5 Bezier curve. Every generation, for each individual (the target):

    1. mutation      mutant = base + scale_factor * (donor_a - donor_b)
                     (base, donor_a and donor_b are random individuals, all different from the target;
                     with --strategy best, base is the best individual of the population)
    2. crossover     trial takes each coordinate from the mutant with probability crossover_rate,
                     else from the target (one random coordinate always comes from the mutant)
    3. bounds        trial is clipped to [-100, 100]
    4. selection     trial replaces the target if it is better by Deb's feasibility rules:
                       - a feasible path beats an infeasible one
                       - between feasible paths, the shorter one wins
                       - between infeasible paths, the one with lower penalty wins

The length is Algorithm 1 and the penalty Algorithm 2 of the assignment. The best
solution is finally verified with N = 10^6 and a margin of 0.1.

Usage:
    python differential_evolution.py -p ../scenarios/scenario1.csv
    python differential_evolution.py -p ../scenarios/scenario3.csv -g 300 --pop 80 -F 0.7 --cr 0.9 --seed 1
    python differential_evolution.py -p ../scenarios/scenario3.csv --seed 1 --no-prune   # original penalty computation
    python differential_evolution.py -p ../scenarios/scenario3.csv --seed 1 --push-init 0.5 --repair-rate 0.1
"""

import argparse
import csv
import sys
import time
from collections.abc import Iterator
from math import exp
from pathlib import Path
from typing import Literal

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, ConfigDict, Field, NonNegativeFloat, PositiveInt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from path_length import NUM_FREE_COORDS, PathParams, path_length  # noqa: E402
from pathviz import control_points, plot_scene  # noqa: E402
from penalty import Scenario, penalty  # noqa: E402
from push_out import STRAIGHT_LINE, push_out, push_out_rollout  # noqa: E402

FloatArray = npt.NDArray[np.float64]

BOUND = 100.0  # control points must lie in [-100, 100]
VALIDATION_SAMPLES = 1_000_000
VALIDATION_MARGIN = 0.1


class DEConfig(BaseModel):
    population_size: int = Field(default=80, ge=4)  # DE/rand/1 needs 3 individuals besides the target
    scale_factor: float = Field(default=0.7, gt=0.0, le=2.0)
    crossover_rate: float = Field(default=0.9, ge=0.0, le=1.0)
    strategy: Literal["rand", "best"] = "rand"  # base of the mutation: a random individual (DE/rand/1) or the best one (DE/best/1)
    generations: PositiveInt = 300
    samples: PositiveInt = 1000  # N_F and N_V used during the optimization
    margin: NonNegativeFloat = exp(-2)  # larger than 0.1 so the solution survives the validation
    seed: int | None = None
    prune: bool = True  # skip the boxes the curve cannot reach in the penalty: same result, only faster
    push_init: float = Field(default=0.0, ge=0.0, le=1.0)  # fraction of the initial population seeded with push-out
    push_noise: NonNegativeFloat = 2.0  # noise added to the straight line before pushing it out
    repair_rate: float = Field(default=0.0, ge=0.0, le=1.0)  # probability of repairing a trial with push-out
    push_steps: PositiveInt = 200  # maximum push-out steps per repair
    seed_push: bool = True  # push the seeded individuals out of the boxes (False: only the straight line plus noise)
    seed_start: Literal["line", "random"] = "line"  # seeded individuals start from the straight line plus noise, or at random
    push_patience: PositiveInt | None = None  # repair: stop pushing a trial when it stalls for this many steps
    push_min_improvement: float = Field(default=0.01, ge=0.0, lt=1.0)  # repair: minimum penalty drop over push_patience steps
    push_clusters: bool = True  # push out of clusters of connected boxes instead of box by box
    push_direction: Literal["shortest", "random", "rollout"] = "shortest"  # seeding: how each cluster's escape direction is chosen


class Evaluation(BaseModel):
    length: float
    penalty: float

    @property
    def feasible(self) -> bool:
        return self.penalty == 0.0


class GenerationStats(BaseModel):
    generation: int
    evaluations: int
    best_length: float
    best_penalty: float
    feasible_count: int


class DEResult(BaseModel):
    best: list[float]
    evaluation: Evaluation
    history: list[GenerationStats]
    seconds: float


def better(candidate_length: float, candidate_penalty: float, incumbent_length: float, incumbent_penalty: float) -> bool:
    """Deb's feasibility rules: True if the candidate is at least as good as the incumbent."""

    if candidate_penalty == 0.0 and incumbent_penalty == 0.0:
        return candidate_length <= incumbent_length
    if candidate_penalty == 0.0 or incumbent_penalty == 0.0:
        return candidate_penalty == 0.0
    return candidate_penalty <= incumbent_penalty


def evaluate(individual: FloatArray, boxes: FloatArray, samples: int, margin: float, prune: bool = True) -> Evaluation:
    params = PathParams(coords=individual.tolist())
    return Evaluation(
        length=path_length(params, N=samples), penalty=penalty(params, boxes, N=samples, margin=margin, prune=prune)
    )


def init_bounds(boxes: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Box where the initial population is drawn: the scenario's bounding box, within [-100, 100].

    Sampling the whole [-100, 100] range would waste most of the population on paths far outside the room.
    """

    lower = np.array([min(boxes[:, 0].min(), 0.0), min(boxes[:, 2].min(), 0.0)])
    upper = np.array([max(boxes[:, 1].max(), 10.0), max(boxes[:, 3].max(), 0.0)])
    lower, upper = np.clip(lower, -BOUND, BOUND), np.clip(upper, -BOUND, BOUND)
    return np.tile(lower, NUM_FREE_COORDS // 2), np.tile(upper, NUM_FREE_COORDS // 2)


class GenerationState(BaseModel):
    """Snapshot of the population after a generation (generation 0 is the initial population)."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    stats: GenerationStats
    population: FloatArray  # (population_size, 8)
    lengths: FloatArray
    penalties: FloatArray
    # Generation 0 only: the population after every push-out step of the seeding (--push-init), for visualization
    seeding: list[FloatArray] = Field(default_factory=list)

    @property
    def best(self) -> int:
        return best_index(self.lengths, self.penalties)


def push_evaluations(steps: int, max_steps: int) -> int:
    """Penalty computations of a push-out of `steps` steps, counted as function evaluations.

    Every step computes the penalty twice: to check whether the curve is already valid, and to
    compute the push. A push-out that stops before `max_steps` also makes a final check.
    """

    checks = steps + 1 if steps < max_steps else max_steps
    return checks + steps


def evolve(boxes: FloatArray, config: DEConfig) -> Iterator[GenerationState]:
    """Runs DE and yields the state after the initial population and after every generation."""

    rng = np.random.default_rng(config.seed)
    population_size, dimensions = config.population_size, NUM_FREE_COORDS

    lower, upper = init_bounds(boxes)
    population = rng.uniform(lower, upper, size=(population_size, dimensions))
    # Seeded individuals: the straight line plus noise, pushed out of the boxes
    traces: list[tuple[int, list[FloatArray]]] = []
    push_cost = 0  # penalty computations of the push-out, counted as function evaluations (not counted for rollout)
    for index in range(round(config.push_init * population_size)):
        if config.seed_start == "line":
            start = np.array(STRAIGHT_LINE) + rng.normal(0.0, config.push_noise, size=dimensions)
        else:
            start = rng.uniform(lower, upper)
        trace: list[FloatArray] = []
        if not config.seed_push:
            population[index] = start
        elif config.push_direction == "rollout" and config.push_clusters:
            population[index] = push_out_rollout(
                start, boxes, N=config.samples, margin=config.margin, max_steps=config.push_steps, trace=trace
            )[0]
        else:
            population[index], steps = push_out(
                start, boxes, N=config.samples, margin=config.margin, max_steps=config.push_steps, clusters=config.push_clusters,
                rng=rng if config.push_direction == "random" else None, trace=trace,
            )
            push_cost += push_evaluations(steps, config.push_steps)
        traces.append((index, trace))

    # Population after every push-out step (individuals that are done keep their final position)
    seeding: list[FloatArray] = []
    for step in range(max((len(trace) for _, trace in traces), default=0)):
        frame = population.copy()
        for index, trace in traces:
            frame[index] = trace[min(step, len(trace) - 1)]
        seeding.append(frame)

    initial = [evaluate(individual, boxes, config.samples, config.margin, config.prune) for individual in population]
    lengths = np.array([evaluation.length for evaluation in initial])
    penalties = np.array([evaluation.penalty for evaluation in initial])
    evaluations = population_size + push_cost

    def snapshot(generation: int, seeding: list[FloatArray] | None = None) -> GenerationState:
        best = best_index(lengths, penalties)
        stats = GenerationStats(
            generation=generation, evaluations=evaluations, best_length=lengths[best],
            best_penalty=penalties[best], feasible_count=int((penalties == 0.0).sum()),
        )
        return GenerationState(
            stats=stats, population=population.copy(), lengths=lengths.copy(), penalties=penalties.copy(), seeding=seeding or []
        )

    yield snapshot(0, seeding)
    everyone = np.arange(population_size)
    for generation in range(1, config.generations + 1):
        # Mutation: base, donor_a and donor_b are three distinct individuals, all different from the target.
        # DE/rand/1: the base is random; DE/best/1: the base is the best individual, and the donors are
        # drawn from the others
        if config.strategy == "rand":
            picks = np.array([
                rng.choice(np.delete(everyone, target), size=3, replace=False) for target in range(population_size)
            ])
            base, donor_a, donor_b = population[picks[:, 0]], population[picks[:, 1]], population[picks[:, 2]]
        else:
            best = best_index(lengths, penalties)
            picks = np.array([
                rng.choice(np.setdiff1d(everyone, [target, best]), size=2, replace=False) for target in range(population_size)
            ])
            base, donor_a, donor_b = population[best], population[picks[:, 0]], population[picks[:, 1]]
        mutant = base + config.scale_factor * (donor_a - donor_b)

        # Binomial crossover, forcing at least one coordinate from the mutant
        from_mutant = rng.random((population_size, dimensions)) < config.crossover_rate
        from_mutant[everyone, rng.integers(dimensions, size=population_size)] = True
        trial = np.clip(np.where(from_mutant, mutant, population), -BOUND, BOUND)

        # Repair operator: push some trials out of the boxes before they compete (Lamarckian: the repaired trial is kept)
        if config.repair_rate > 0.0:
            for target in np.flatnonzero(rng.random(population_size) < config.repair_rate):
                trial[target], steps = push_out(
                    trial[target], boxes, N=config.samples, margin=config.margin,
                    max_steps=config.push_steps, clusters=config.push_clusters,
                    patience=config.push_patience, min_improvement=config.push_min_improvement,
                )
                evaluations += push_evaluations(steps, config.push_steps)

        # One-to-one selection with Deb's rules
        for target in range(population_size):
            evaluation = evaluate(trial[target], boxes, config.samples, config.margin, config.prune)
            if better(evaluation.length, evaluation.penalty, lengths[target], penalties[target]):
                population[target] = trial[target]
                lengths[target], penalties[target] = evaluation.length, evaluation.penalty
        evaluations += population_size

        yield snapshot(generation)


def differential_evolution(boxes: FloatArray, config: DEConfig, verbose: bool = True) -> DEResult:
    start = time.perf_counter()
    history: list[GenerationStats] = []
    state: GenerationState | None = None

    for state in evolve(boxes, config):
        stats = state.stats
        history.append(stats)
        if verbose and (stats.generation % 10 == 0 or stats.generation == config.generations):
            print(
                f"gen {stats.generation:4d}  length {stats.best_length:.6f}  penalty {stats.best_penalty:.3e}  "
                f"feasible {stats.feasible_count:3d}/{config.population_size}"
            )

    assert state is not None
    best = state.best
    return DEResult(
        best=state.population[best].tolist(),
        evaluation=Evaluation(length=state.lengths[best], penalty=state.penalties[best]),
        history=history, seconds=time.perf_counter() - start,
    )


def best_index(lengths: FloatArray, penalties: FloatArray) -> int:
    """Best individual by Deb's rules: the shortest feasible one, or the least infeasible one."""

    feasible = penalties == 0.0
    if feasible.any():
        return int(np.flatnonzero(feasible)[lengths[feasible].argmin()])
    return int(penalties.argmin())


def save_results(result: DEResult, validation: Evaluation, boxes: FloatArray, out: Path, title: str):
    out.mkdir(parents=True, exist_ok=True)

    with open(out / "history.csv", "w", newline="") as history_file:
        writer = csv.DictWriter(history_file, fieldnames=list(GenerationStats.model_fields))
        writer.writeheader()
        writer.writerows(stats.model_dump() for stats in result.history)

    (out / "best.txt").write_text(" ".join(f"{coord:.10f}" for coord in result.best) + "\n")

    # Progress curve: length of the best individual, and its penalty while it is still infeasible
    generations = [stats.generation for stats in result.history]
    feasible_generations = [stats.generation for stats in result.history if stats.best_penalty == 0.0]
    feasible_lengths = [stats.best_length for stats in result.history if stats.best_penalty == 0.0]
    fig, (ax_length, ax_penalty) = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
    ax_length.plot(generations, [stats.best_length for stats in result.history], color="0.7", lw=1, label="best (any)")
    ax_length.plot(feasible_generations, feasible_lengths, color="C0", lw=2, label="best feasible")
    ax_length.set_ylabel("length")
    ax_length.legend(fontsize=8)
    ax_length.grid(alpha=0.3)
    penalties = [stats.best_penalty for stats in result.history]
    if any(penalty > 0.0 for penalty in penalties):
        ax_penalty.semilogy(generations, [penalty if penalty > 0.0 else np.nan for penalty in penalties], color="C3")
    else:
        # Nothing to plot on a log scale: say it instead of drawing a meaningless constant line
        ax_penalty.text(0.5, 0.5, "the best path is valid (penalty 0) in every generation", transform=ax_penalty.transAxes,
                        ha="center", va="center", fontsize=10, color="0.3")
        ax_penalty.set_yticks([])
    ax_penalty.set_ylabel("penalty of the best (log)")
    ax_penalty.set_xlabel("generation")
    ax_penalty.grid(alpha=0.3)
    ax_length.set_title(f"{title} - progress curve", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "progress.png", dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(12, 8))
    plot_scene(boxes, control_points(result.best), ax=ax, margin=VALIDATION_MARGIN)
    ax.set_title(
        f"{title} - length {validation.length:.6f}, penalty {validation.penalty:.3e} "
        f"(N = {VALIDATION_SAMPLES}, margin = {VALIDATION_MARGIN})", fontsize=10,
    )
    fig.tight_layout()
    fig.savefig(out / "path.png", dpi=120)
    plt.close(fig)


def add_config_arguments(parser: argparse.ArgumentParser):
    """Command line options of DEConfig, shared by the scripts that run DE."""

    defaults = DEConfig()
    parser.add_argument("--seed", help="Random seed, for reproducible runs.", default=None, type=int)
    parser.add_argument("--pop", "--population-size", dest="population_size", help="Population size.", default=defaults.population_size, type=int)
    parser.add_argument("-F", "--scale-factor", dest="scale_factor", help="Scale factor of the mutation.", default=defaults.scale_factor, type=float)
    parser.add_argument("--cr", "--crossover-rate", dest="crossover_rate", help="Crossover rate.", default=defaults.crossover_rate, type=float)
    parser.add_argument(
        "--strategy", choices=["rand", "best"], default=defaults.strategy,
        help="Base of the mutation: a random individual (DE/rand/1, default) or the best individual (DE/best/1).",
    )
    parser.add_argument("-g", "--generations", help="Number of generations.", default=defaults.generations, type=int)
    parser.add_argument("-n", "--samples", help="Resolution N for the length and penalty during the optimization.", default=defaults.samples, type=int)
    parser.add_argument("-m", "--margin", help="Safety margin used during the optimization.", default=defaults.margin, type=float)
    parser.add_argument(
        "--prune", action=argparse.BooleanOptionalAction, default=defaults.prune,
        help="Skip the boxes the curve cannot reach when computing the penalty (same result, faster). Use --no-prune for the original computation.",
    )
    parser.add_argument(
        "--push-init", dest="push_init", default=defaults.push_init, type=float,
        help="Fraction of the initial population started from the straight line (plus noise) and pushed out of the boxes.",
    )
    parser.add_argument(
        "--push-noise", dest="push_noise", default=defaults.push_noise, type=float,
        help="Standard deviation of the noise added to the straight line for --push-init.",
    )
    parser.add_argument(
        "--repair-rate", dest="repair_rate", default=defaults.repair_rate, type=float,
        help="Probability that a trial is pushed out of the boxes before the selection.",
    )
    parser.add_argument(
        "--seed-start", dest="seed_start", choices=["line", "random"], default=defaults.seed_start,
        help="Start of the seeded individuals (--push-init): the straight line plus noise (default), or random curves.",
    )
    parser.add_argument(
        "--seed-push", dest="seed_push", action=argparse.BooleanOptionalAction, default=defaults.seed_push,
        help="Push the seeded individuals (--push-init) out of the boxes (default); with --no-seed-push they are only the "
        "straight line plus noise.",
    )
    parser.add_argument(
        "--push-patience", dest="push_patience", default=defaults.push_patience, type=int,
        help="Repair: stop pushing a trial when its penalty has not dropped by --push-min-improvement over this many steps.",
    )
    parser.add_argument(
        "--push-min-improvement", dest="push_min_improvement", default=defaults.push_min_improvement, type=float,
        help="Repair: minimum relative drop of the penalty over --push-patience steps to keep pushing.",
    )
    parser.add_argument(
        "--push-steps", dest="push_steps", default=defaults.push_steps, type=int,
        help="Maximum push-out steps for --push-init and --repair-rate.",
    )
    parser.add_argument(
        "--push-clusters", dest="push_clusters", action=argparse.BooleanOptionalAction, default=defaults.push_clusters,
        help="Push out of clusters of connected boxes (default), or box by box with --no-push-clusters.",
    )
    parser.add_argument(
        "--push-direction", dest="push_direction", choices=["shortest", "random", "rollout"], default=defaults.push_direction,
        help="When seeding with --push-init, how each cluster's escape direction is chosen: the shortest escape, at random "
        "(favouring the shorter escape), or by trying both and keeping the one whose final path is best (rollout).",
    )


def config_from_arguments(raw: argparse.Namespace) -> DEConfig:
    return DEConfig.model_validate({name: getattr(raw, name) for name in DEConfig.model_fields})


class Args(BaseModel):
    path: Path
    out: Path | None
    config: DEConfig


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Optimize the Bezier path of a scenario with Differential Evolution.")

    parser.add_argument("-p", "--path", help="Path to scenario file. Should contain the coordinates for each box.", required=True)
    add_config_arguments(parser)
    parser.add_argument("-o", "--out", help="Output folder (default: evol-algorithms/results/<scenario>).", default=None)

    raw = parser.parse_args()
    args = Args(
        path=raw.path, out=raw.out,
        config=config_from_arguments(raw),
    )

    boxes = Scenario.from_csv(args.path).as_array()
    print(f"{args.path}: {len(boxes)} boxes, {args.config}")
    result = differential_evolution(boxes, args.config)

    print(f"\nvalidating with N = {VALIDATION_SAMPLES}, margin = {VALIDATION_MARGIN}...")
    validation = evaluate(np.array(result.best), boxes, VALIDATION_SAMPLES, VALIDATION_MARGIN, args.config.prune)

    out = args.out or Path(__file__).resolve().parent / "results" / args.path.stem
    save_results(result, validation, boxes, out, title=args.path.stem)

    print(f"time      {result.seconds:.1f} s, {result.history[-1].evaluations} evaluations")
    print(f"optimized length {result.evaluation.length:.6f}  penalty {result.evaluation.penalty:.3e}")
    print(f"validated length {validation.length:.6f}  penalty {validation.penalty:.3e}  feasible {'yes' if validation.feasible else 'NO'}")
    print(f"best      {' '.join(f'{coord:.6f}' for coord in result.best)}")
    print(f"results   {out}")
