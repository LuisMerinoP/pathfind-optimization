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
