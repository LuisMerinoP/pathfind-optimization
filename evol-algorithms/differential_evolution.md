# Differential Evolution (DE/rand/1/bin)

Differential Evolution is a population-based evolutionary algorithm for continuous problems. Each new candidate is built by adding the scaled difference between two individuals to a third one, so the step size adapts on its own: large while the population is spread out, small as it converges.

## Encoding

Each individual is the vector of the 4 free control points of the Bezier curve (P0 = (0, 0) and P5 = (10, 0) are fixed):

```text
individual = [P1x, P1y, P2x, P2y, P3x, P3y, P4x, P4y]    with every coordinate in [-100, 100]
```

Each individual is evaluated with:

- **length**: Algorithm 1 of the assignment (`path_length`)
- **penalty**: Algorithm 2 of the assignment (`penalty`); the path is feasible when `penalty = 0`

## Parameters

| Parameter | Meaning | Default |
| --- | --- | --- |
| `population_size` | Number of individuals | 80 |
| `scale_factor` | Multiplies the difference between the two donors in the mutation | 0.7 |
| `crossover_rate` | Probability of taking each coordinate from the mutant | 0.9 |
| `generations` | Number of iterations | 300 |

## Vectors in each step

| Name | What it is |
| --- | --- |
| `target` | The individual of the population being improved |
| `base`, `donor_a`, `donor_b` | Three random individuals, distinct and different from the target |
| `mutant` | `base` moved by the scaled difference between the donors |
| `trial` | Mix of `mutant` and `target`, coordinate by coordinate; the candidate that competes with the target |

## Pseudocode

```text
initialize population uniformly inside the scenario's bounding box
evaluate length and penalty of every individual

for generation = 1 to generations:
    for each target in population:
        # 1. Mutation
        pick base, donor_a, donor_b at random (distinct and != target)
        mutant = base + scale_factor * (donor_a - donor_b)

        # 2. Binomial crossover
        forced = random coordinate index in 1..8
        for coordinate = 1 to 8:
            if random() < crossover_rate or coordinate == forced:
                trial[coordinate] = mutant[coordinate]
            else:
                trial[coordinate] = target[coordinate]

        # 3. Bounds
        trial = clip(trial, -100, 100)

        # 4. Selection: one-to-one, with Deb's rules
        if better(trial, target):
            replace target with trial

    record the best individual of the generation (progress curve)

return the best individual
```

`forced` guarantees that the trial differs from the target in at least one coordinate.

## Constraint handling: Deb's feasibility rules

The comparison `better(candidate, incumbent)` does not need a penalty weight:

```text
better(candidate, incumbent):
    if both are feasible:          return candidate.length <= incumbent.length
    if only one is feasible:       return candidate is the feasible one
    if both are infeasible:        return candidate.penalty <= incumbent.penalty
```

The best individual is the shortest feasible one or, if there is none, the one with the lowest penalty.

## Validation

The optimization uses a coarse resolution (N = 1000) and a larger margin (ε = e⁻² ≈ 0.135) for speed and safety. The final solution is re-evaluated with N = 10⁶ and ε = 0.1, as required by the assignment.
