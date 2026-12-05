"""Differential Evolution (DE/rand/1/bin) for the robot path-planning assignment.

Each individual is the vector of the 8 free coordinates P1x, P1y, ..., P4x, P4y of
the degree-5 Bezier curve. Every generation, for each individual (the target):

    1. mutation      mutant = base + scale_factor * (donor_a - donor_b)
                     (base, donor_a and donor_b are random individuals, all different from the target)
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
"""

import argparse
import csv
import sys
import time
from collections.abc import Iterator
from math import exp
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, ConfigDict, Field, NonNegativeFloat, PositiveInt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from path_length import NUM_FREE_COORDS, PathParams, path_length  # noqa: E402
from pathviz import control_points, plot_scene  # noqa: E402
from penalty import Scenario, penalty  # noqa: E402

FloatArray = npt.NDArray[np.float64]

BOUND = 100.0  # control points must lie in [-100, 100]
VALIDATION_SAMPLES = 1_000_000
VALIDATION_MARGIN = 0.1


class DEConfig(BaseModel):
    population_size: int = Field(default=80, ge=4)  # DE/rand/1 needs 3 individuals besides the target
    scale_factor: float = Field(default=0.7, gt=0.0, le=2.0)
    crossover_rate: float = Field(default=0.9, ge=0.0, le=1.0)
    generations: PositiveInt = 300
    samples: PositiveInt = 1000  # N_F and N_V used during the optimization
    margin: NonNegativeFloat = exp(-2)  # larger than 0.1 so the solution survives the validation
    seed: int | None = None
    prune: bool = True  # skip the boxes the curve cannot reach in the penalty: same result, only faster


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

    @property
    def best(self) -> int:
        return best_index(self.lengths, self.penalties)


def evolve(boxes: FloatArray, config: DEConfig) -> Iterator[GenerationState]:
    """Runs DE and yields the state after the initial population and after every generation."""

    rng = np.random.default_rng(config.seed)
    population_size, dimensions = config.population_size, NUM_FREE_COORDS

    lower, upper = init_bounds(boxes)
    population = rng.uniform(lower, upper, size=(population_size, dimensions))
    initial = [evaluate(individual, boxes, config.samples, config.margin, config.prune) for individual in population]
    lengths = np.array([evaluation.length for evaluation in initial])
    penalties = np.array([evaluation.penalty for evaluation in initial])
    evaluations = population_size

    def snapshot(generation: int) -> GenerationState:
        best = best_index(lengths, penalties)
        stats = GenerationStats(
            generation=generation, evaluations=evaluations, best_length=lengths[best],
            best_penalty=penalties[best], feasible_count=int((penalties == 0.0).sum()),
        )
        return GenerationState(stats=stats, population=population.copy(), lengths=lengths.copy(), penalties=penalties.copy())

    yield snapshot(0)
    everyone = np.arange(population_size)
    for generation in range(1, config.generations + 1):
        # Mutation: base, donor_a and donor_b are three distinct individuals, all different from the target
        picks = np.array([
            rng.choice(np.delete(everyone, target), size=3, replace=False) for target in range(population_size)
        ])
        base, donor_a, donor_b = population[picks[:, 0]], population[picks[:, 1]], population[picks[:, 2]]
        mutant = base + config.scale_factor * (donor_a - donor_b)

        # Binomial crossover, forcing at least one coordinate from the mutant
        from_mutant = rng.random((population_size, dimensions)) < config.crossover_rate
        from_mutant[everyone, rng.integers(dimensions, size=population_size)] = True
        trial = np.clip(np.where(from_mutant, mutant, population), -BOUND, BOUND)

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
    ax_penalty.semilogy(generations, [max(stats.best_penalty, 1e-12) for stats in result.history], color="C3")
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


class Args(BaseModel):
    path: Path
    out: Path | None
    config: DEConfig


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Optimize the Bezier path of a scenario with Differential Evolution.")

    parser.add_argument("-p", "--path", help="Path to scenario file. Should contain the coordinates for each box.", required=True)
    parser.add_argument("--pop", "--population-size", dest="population_size", help="Population size.", default=80, type=int)
    parser.add_argument("-F", "--scale-factor", dest="scale_factor", help="Scale factor of the mutation.", default=0.7, type=float)
    parser.add_argument("--cr", "--crossover-rate", dest="crossover_rate", help="Crossover rate.", default=0.9, type=float)
    parser.add_argument("-g", "--generations", help="Number of generations.", default=300, type=int)
    parser.add_argument("-n", "--samples", help="Resolution N for the length and penalty during the optimization.", default=1000, type=int)
    parser.add_argument("-m", "--margin", help="Safety margin used during the optimization.", default=exp(-2), type=float)
    parser.add_argument("--seed", help="Random seed, for reproducible runs.", default=None, type=int)
    parser.add_argument(
        "--prune", action=argparse.BooleanOptionalAction, default=True,
        help="Skip the boxes the curve cannot reach when computing the penalty (same result, faster). Use --no-prune for the original computation.",
    )
    parser.add_argument("-o", "--out", help="Output folder (default: evol-algorithms/results/<scenario>).", default=None)

    raw = parser.parse_args()
    args = Args(
        path=raw.path, out=raw.out,
        config=DEConfig(
            population_size=raw.population_size, scale_factor=raw.scale_factor, crossover_rate=raw.crossover_rate,
            generations=raw.generations, samples=raw.samples, margin=raw.margin, seed=raw.seed,
            prune=raw.prune,
        ),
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
