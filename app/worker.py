"""Runs one DE case in its own process and reports its progress through a queue.

Messages put on the queue:
    ("generation", Progress)   after the initial population and after every generation
    ("done", Summary)          at the end, with the validation of the best path
    ("error", str)             if the run failed (traceback)
"""

import sys
import time
import traceback
from multiprocessing import Queue
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "evol-algorithms"), str(ROOT / "scripts")]

import numpy as np  # noqa: E402
from pydantic import BaseModel, ConfigDict  # noqa: E402

from differential_evolution import VALIDATION_MARGIN, VALIDATION_SAMPLES, DEConfig, evaluate, evolve  # noqa: E402
from penalty import Scenario  # noqa: E402

CONVERGENCE_TOLERANCE = 1e-3  # converged when the best length is within 0.1% of the final one


class Progress(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    generation: int
    seconds: float
    evaluations: int
    best_length: float
    best_penalty: float
    feasible_count: int
    population: np.ndarray  # (NP, 8)
    penalties: np.ndarray  # (NP,)
    best: int  # index of the best individual


class Summary(BaseModel):
    best: list[float]
    optimized_length: float
    optimized_penalty: float
    validated_length: float
    validated_penalty: float
    valid: bool
    generations: int
    evaluations: int
    seconds: float
    first_valid_generation: int | None
    convergence_generation: int | None
    convergence_evaluations: int | None
    convergence_seconds: float | None


def run_case(scenario_path: str, config: DEConfig, queue: Queue):
    try:
        boxes = Scenario.from_csv(Path(scenario_path)).as_array()
        start = time.perf_counter()
        history: list[Progress] = []
        state = None
        for state in evolve(boxes, config):
            progress = Progress(
                generation=state.stats.generation, seconds=time.perf_counter() - start,
                evaluations=state.stats.evaluations, best_length=state.stats.best_length,
                best_penalty=state.stats.best_penalty, feasible_count=state.stats.feasible_count,
                population=state.population, penalties=state.penalties, best=state.best,
            )
            history.append(progress.model_copy(update={"population": np.empty((0, 8)), "penalties": np.empty(0)}))
            queue.put(("generation", progress))

        assert state is not None
        seconds = time.perf_counter() - start
        best = state.population[state.best]
        validation = evaluate(best, boxes, VALIDATION_SAMPLES, VALIDATION_MARGIN)

        final = history[-1]
        first_valid = next((item.generation for item in history if item.best_penalty == 0.0), None)
        converged = None
        if final.best_penalty == 0.0:
            converged = next(
                item for item in history
                if item.best_penalty == 0.0 and item.best_length <= final.best_length * (1 + CONVERGENCE_TOLERANCE)
            )
        queue.put(("done", Summary(
            best=best.tolist(), optimized_length=final.best_length, optimized_penalty=final.best_penalty,
            validated_length=validation.length, validated_penalty=validation.penalty, valid=validation.feasible,
            generations=final.generation, evaluations=final.evaluations, seconds=seconds,
            first_valid_generation=first_valid,
            convergence_generation=None if converged is None else converged.generation,
            convergence_evaluations=None if converged is None else converged.evaluations,
            convergence_seconds=None if converged is None else converged.seconds,
        )))
    except Exception:
        queue.put(("error", traceback.format_exc()))
