# Robot path planning with Differential Evolution

## Faster penalty evaluation: skipping boxes the curve cannot reach

### Motivation

The penalty of Algorithm 2 compares every sample of the curve against every box, so each evaluation costs N × M comparisons. With N = 1000 samples and the M = 300 boxes of scenario 3, that is 300 000 comparisons per individual, and the optimization evaluates tens of thousands of individuals. The penalty dominates the run time: a 300-generation run on scenario 3 took 154 s, which makes it impractical to run the multiple executions needed to tune the algorithm.

Most of those comparisons are wasted: a given curve only passes near a few boxes, and every box it does not enter contributes exactly 0 to the sum.

### Idea

We skip the (sample, box) pairs whose penalty is guaranteed to be 0, in two stages.

**1. Convex hull of the control points.** A Bezier curve is a weighted average of its control points, B(t) = Σ b₅,ₖ(t) Pₖ, where the Bernstein weights b₅,ₖ(t) are non-negative and add up to 1. So every point of the curve lies inside the convex hull of P0..P5, and therefore inside their bounding rectangle. A box (expanded by the margin ε) that does not overlap that rectangle cannot be touched by the curve, and is discarded before sampling.

**2. Bounding rectangles of chunks of samples.** The control points can be spread out even when the curve is not, so the first stage alone still kept 190–240 of the 300 boxes in scenario 3. The samples are therefore split into consecutive chunks of 64, and each chunk is only compared against the boxes that overlap the chunk's own bounding rectangle. If a chunk's rectangle does not overlap an expanded box, none of its samples is inside the box, so all their penalties are 0.

Only the remaining (chunk, box) pairs are computed, and the total is still divided by N × M as in equation (4).

### Exactness

The pruning only skips terms that are exactly 0, so it does not approximate anything. We checked it against the original computation on the populations of all three scenarios:

- the largest difference in the penalty was below 10⁻¹⁶ (floating point rounding from summing in a different order)
- no individual changed between feasible and infeasible
- a full Differential Evolution run with the same seed produced exactly the same best solution with and without pruning

### Results

Time per penalty evaluation (N = 1000, ε = e⁻²), averaged over the initial population and the population after 300 generations (seed 1):

| Scenario | Boxes | Without pruning | With pruning | Speed-up |
| --- | --- | --- | --- | --- |
| 1 | 5 | ~75 µs | ~83 µs | ~0.9× |
| 2 | 18 | ~165–295 µs | ~80 µs | ~2–3.5× |
| 3 | 300 | ~6.2–6.7 ms | ~125–145 µs | ~45–50× |

End-to-end on scenario 3:

| | Without pruning | With pruning |
| --- | --- | --- |
| Differential Evolution, 300 generations (24 080 evaluations) | 154 s | 4.4 s |
| Final validation, N = 10⁶ | 10.5 s | 0.12 s |

The pruning is a pure speed optimization: it does not change which solutions the algorithm finds, and in particular it does not help it find better paths in scenario 3. It can be switched off with `--no-prune` to run the original computation of Algorithm 2.

Pruning pays off when there are many boxes and each curve only passes near a few of them, which is exactly the case of scenario 3. In scenario 1, with only 5 boxes, there is almost nothing to skip and the extra bookkeeping makes it slightly slower, but the difference is a few microseconds per evaluation.

The speed-up does not change the search itself, but it makes it affordable to use larger populations, more generations and several runs per configuration, which we will use to improve the search on scenario 3.

## Push-out seeding: starting from paths that avoid the boxes

### The problem with plain DE

Plain DE (DE/rand/1/bin with Deb's feasibility rules, population drawn at random in the scenario's bounding box) works on scenario 1, is unreliable on scenario 2, and fails on scenario 3. In scenario 3 the feasible routes go through narrow gaps between boxes, which a random population almost never hits. While no individual is feasible, Deb's rules compare penalties only, and the cheapest way to lower the penalty is to swing the curve out of the obstacle field. The population becomes feasible through a long detour (lengths 77–184), and the result is sampled too coarsely to pass the final check.

### Idea

Instead of starting from random curves, we start from the straight line between start and goal (plus some random noise) and **push the curve out of the boxes** step by step. These pushed-out paths form the initial population, and DE then shortens them.

The push-out uses the fact that the curve is linear in its control points: B(t) = Σ b₅,ₖ(t) Pₖ, so moving Pₖ by δ moves every sample B(tᵢ) by b₅,ₖ(tᵢ)·δ. One push step:

1. **Find the samples inside the boxes** (expanded by the margin ε). This reuses the pruned penalty computation.
2. **Group the boxes into clusters.** Boxes whose expanded rectangles overlap are joined into one obstacle, since the gap between them is narrower than 2ε and cannot be crossed anyway. The bounding walls of the room are left out of the grouping; otherwise every inner wall attached to them would merge into one cluster spanning the whole room.
3. **Choose the escape direction of each cluster.** The samples escape across the direction in which the curve crosses the cluster (escaping along it would only slide them along the curve). For both ways (e.g. up and down), every sample walks until it is clear of the whole cluster, jumping over neighbouring boxes if needed, and the cluster escapes in the direction with the smallest total distance.
4. **Move the control points.** We only control P1..P4, so we look for the move of P1..P4 whose induced displacement of the samples best matches their escape vectors: a small least squares problem (a 4×4 system, slightly regularized). No control point moves more than 0.5 per step, so the curve is pushed little by little.

The step is repeated until the path is feasible (penalty 0), up to 200 steps.

Grouping the boxes is essential. Pushing box by box moves the samples out of one box straight into its neighbour, and the curve gets stuck. Starting from the straight line plus noise (standard deviation 2) in scenario 3 with ε = e⁻², 24 out of 30 push-outs end feasible with clusters, against 1 out of 30 box by box.

### How it fits into Differential Evolution

The push-out is only used to build the initial population (`--push-init 1.0`: every individual is seeded). From generation 1 on, every candidate is produced by the unchanged DE operators: mutation, crossover and selection with Deb's rules. The method is therefore still DE, with a problem-specific initialization, similar in spirit to the greedy construction phase of GRASP. The push-out only makes the paths feasible; shortening them is done by DE (from about 11.7–12.4 down to about 11.6 in scenario 3).

### Results

Final length after the validation (N = 10⁶, ε = 0.1), 5 seeds, 300 generations, population 80, F = 0.7, CR = 0.9, optimization with N = 1000 and ε = e⁻²:

| Scenario | Plain DE | Push-out seeding |
| --- | --- | --- |
| 1 | 10.348–10.358, 5/5 valid, 2.9 s/run | 10.339–10.346, 5/5 valid, 3.0 s/run |
| 2 | 11.19–238.9, 3/5 valid, 3.2 s/run | 10.707–10.725, 5/5 valid, 3.4 s/run |
| 3 | 77–184, 0/5 valid, 4.3 s/run | 11.592–11.608, 5/5 valid, 7.0 s/run |

Push-out seeding makes the algorithm reliable in all three scenarios and gives the shortest paths in each. Its extra cost is the push-out of the initial population, paid once before generation 0; it is largest in scenario 3, where more boxes are hit and more push steps are needed.

The narrow spread of the results (e.g. 11.592–11.608 in scenario 3) shows that the runs converge to the same route. The seed only changes the noise of the initial paths and the random choices of DE, not the outcome.
