# Robot path planning with Differential Evolution

## Index

- [1. Problem explanation](#1-problem-explanation)
  - [1.1 Introduction](#11-introduction)
  - [1.2 Encoding](#12-encoding)
  - [1.3 Parameters](#13-parameters)
  - [1.4 Vectors in each step](#14-vectors-in-each-step)
  - [1.5 Pseudocode](#15-pseudocode)
  - [1.6 Strategy: DE/rand/1 or DE/best/1](#16-strategy-derand1-or-debest1)
  - [1.7 Constraint handling: Deb's feasibility rules](#17-constraint-handling-debs-feasibility-rules)
  - [1.8 Validation](#18-validation)
  - [1.9 The push-out](#19-the-push-out)
- [2. Problem analysis](#2-problem-analysis)
  - [2.1 Parameter analysis: plain DE from a random start](#21-parameter-analysis-plain-de-from-a-random-start)
  - [2.2 With and without the push-out](#22-with-and-without-the-push-out)
- [3. Design choices](#3-design-choices)
  - [3.1 Clusters in the push-out](#31-clusters-in-the-push-out)
  - [3.2 Straight line start](#32-straight-line-start)
  - [3.3 Faster penalty evaluation](#33-faster-penalty-evaluation)
- [4. Deliverables](#4-deliverables)
- [5. Conclusions](#5-conclusions)
- [6. How to reproduce](#6-how-to-reproduce)

## 1. Problem explanation

### 1.1 Introduction

The goal is to find the shortest path from (0, 0) to (10, 0) that does not cross any of the boxes of a scenario, keeping a safety margin ε around them. The path is a degree-5 Bezier curve, so the search is over the 8 coordinates of its 4 free control points. Its length is computed with Algorithm 1 of the assignment and its collisions with the penalty of Algorithm 2.

We solve it with Differential Evolution (DE), a population-based evolutionary algorithm for continuous problems. Each new candidate is built by adding the scaled difference between two individuals to a third one, so the step size adapts on its own: large while the population is spread out, small as it converges. Collisions are handled with Deb's feasibility rules: a path without collisions always beats one with collisions, and between two paths without collisions the shorter one wins.

With the standard parameters (strategy rand), plain DE solves scenario 1, is unreliable in scenario 2, and fails in scenario 3. In scenario 3 the short routes go through narrow gaps between clusters of boxes. A random population rarely lands in them, and the first valid paths it finds are usually long detours around the obstacle field, which Deb's rules then keep. Strategy best makes scenarios 1 and 2 reliable, and with a large population (NP 160) it reaches the short route of scenario 3, but only in 3 of 5 runs (section 2.1).

To help DE we use a problem-specific heuristic, the **push-out**: it takes a curve that crosses some boxes and deforms it step by step until it is clear of them. Boxes that touch each other are treated as one obstacle (a cluster), each crossing escapes through the side of the cluster that is closest, and the 4 control points are moved together so that the curve follows. The push-out is local: it only accepts moves that reduce the penalty of the current crossings, and it has no knowledge of the layout of the room. This makes some curves not repairable by the push-out, even though a valid curve always exists. It repairs most curves that start near the straight line between start and goal (47 out of 60 in scenario 3), but few random curves (7 out of 60). Making it aware of the room would be a path-planning method of its own, and is out of the scope of this work.

The push-out can be combined with DE in two ways, which give the two solutions of this work:

| Solution | Initial curves | Push-out applied to | Scenario 3 (strategy best, NP 80, 5 runs, section 2.2) |
| --- | --- | --- | --- |
| Plain DE (reference) | random | – (no push-out) | valid in 1 of 5 runs (a detour of 104.8); with NP 160, 3 of 5 runs (11.58–11.63) |
| **DE with push-out repair** | the straight line plus noise, **not pushed out** (it crosses the boxes) | every new candidate, after the mutation and the crossover, before the selection | valid in every run, 11.5769–11.5859, about 150 000 evaluations and 27 s per run |
| **DE with push-out seeding** | the straight line plus noise | only the initial curves, once, before DE starts | valid in every run, 11.5782–11.5846, about 34 000 evaluations and 8 s per run |

In the first one, DE does the search: the push-out is part of the generation of each candidate, and the population evolves from curves that cross the boxes. In our tests it does not work from random initial curves, for the reason above. In the second one, most of the work is done before DE starts: the push-out chooses the route around the obstacles, and DE then shortens the paths a little (in scenario 3, from 11.695 to 11.572 in the run of part 4). With strategy best both give equally short paths, and seeding needs about 4 times fewer evaluations, so it is the method of part 4.

The document has four parts:

1. **Problem explanation:** the algorithm (encoding, parameters, pseudocode, strategy, constraint handling, validation) and the push-out.
2. **Problem analysis:** the influence of the DE parameters (population size, F (scale factor), CR (crossover rate) and the strategy) on plain DE, and the comparison of DE with and without the push-out.
3. **Design choices:** what each design choice contributes: the clusters of the push-out, the straight line start, and the faster penalty evaluation.
4. **Deliverables:** the answers to the assignment, for the best method.

### 1.2 Encoding

Each individual is the vector of the 4 free control points of the Bezier curve (P0 = (0, 0) and P5 = (10, 0) are fixed):

```text
individual = [P1x, P1y, P2x, P2y, P3x, P3y, P4x, P4y]    with every coordinate in [-100, 100]
```

Each individual is evaluated with:

- **length**: Algorithm 1 of the assignment (`path_length`)
- **penalty**: Algorithm 2 of the assignment (`penalty`); the path is feasible when `penalty = 0`

### 1.3 Parameters

| Parameter | Meaning | Default |
| --- | --- | --- |
| `population_size` | Number of individuals | 80 |
| `scale_factor` | Multiplies the difference between the two donors in the mutation | 0.7 |
| `crossover_rate` | Probability of taking each coordinate from the mutant | 0.9 |
| `strategy` | Base of the mutation: `rand` (a random individual, DE/rand/1) or `best` (the best individual, DE/best/1) | `rand` |
| `generations` | Number of iterations | 300 |

Options of the evaluation and of the push-out (command line options in brackets):

| Option | Meaning | Default |
| --- | --- | --- |
| margin ε (`-m`) | Safety margin around the boxes during the optimization (the validation always uses 0.1) | e⁻² ≈ 0.135 |
| N (`-n`) | Samples of the curve for the length and the penalty during the optimization | 1000 |
| initial curves (`--push-init`, `--seed-start`) | Fraction of the initial population started from the straight line plus noise (the rest is random), or from random curves | 0 (all random) |
| push-out seeding (`--seed-push`) | Push the initial curves out of the boxes | on, when `--push-init` > 0 |
| push-out repair (`--repair-rate`) | Probability of pushing out each new candidate before the selection | 0 |
| push-out clusters (`--push-clusters`) | Treat touching boxes as one obstacle in the push-out | on |
| push steps (`--push-steps`) | Maximum steps of one push-out | 200 |
| patience (`--push-patience`, `--push-min-improvement`) | Repair: stop pushing a candidate when its penalty has not dropped by this fraction over this many steps | off (0.1% over 40 steps in the repair method) |
| pruning (`--prune`) | Skip the boxes the curve cannot reach when computing the penalty (same results, faster) | on |

### 1.4 Vectors in each step

| Name | What it is |
| --- | --- |
| `target` | The individual of the population being improved |
| `base`, `donor_a`, `donor_b` | Three individuals, distinct and different from the target. With `rand` all three are random; with `best` the base is the best individual and the donors are random |
| `mutant` | `base` moved by the scaled difference between the donors |
| `trial` | Mix of `mutant` and `target`, coordinate by coordinate; the candidate that competes with the target |

### 1.5 Pseudocode

```text
initialize population uniformly inside the scenario's bounding box
evaluate length and penalty of every individual

for generation = 1 to generations:
    for each target in population:
        # 1. Mutation
        if strategy == rand:
            pick base, donor_a, donor_b at random (distinct and != target)
        if strategy == best:
            base = best individual of the population
            pick donor_a, donor_b at random (distinct, != target and != base)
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

### 1.6 Strategy: DE/rand/1 or DE/best/1

DE variants are named DE/x/y/z: x is the base of the mutation, y the number of difference vectors and z the crossover type. Both strategies here use one difference vector and binomial crossover; they only differ in the base:

| Strategy | Base | Behaviour |
| --- | --- | --- |
| DE/rand/1 (`--strategy rand`, default) | a random individual | Every individual can lead the search, so more exploration and slower convergence |
| DE/best/1 (`--strategy best`) | the best individual of the population | Every mutant is built around the current best, so faster convergence but less exploration, and a higher risk of settling in one route too early |

### 1.7 Constraint handling: Deb's feasibility rules

The comparison `better(candidate, incumbent)` does not need a penalty weight:

```text
better(candidate, incumbent):
    if both are feasible:          return candidate.length <= incumbent.length
    if only one is feasible:       return candidate is the feasible one
    if both are infeasible:        return candidate.penalty <= incumbent.penalty
```

The best individual is the shortest feasible one or, if there is none, the one with the lowest penalty.

### 1.8 Validation

The optimization uses a coarse resolution (N = 1000) and a larger margin (ε = e⁻² ≈ 0.135) for speed and safety. The final solution is re-evaluated with N = 10⁶ and ε = 0.1, as required by the assignment.

### 1.9 The push-out

Plain DE starts from random curves. In scenario 3 the short routes pass through narrow gaps between clusters of boxes, which random curves rarely hit: with the standard parameters the population ends up in a long detour around the obstacle field, and only strategy best with a large population reaches the short route, in 3 of 5 runs (see section 2.1). The push-out is a problem-specific heuristic that helps DE reach it reliably. It is used in two ways; neither changes the mutation, the crossover or the selection.

#### How it works

The push-out deforms a curve step by step until it is clear of the boxes (`scripts/push_out.py`):

```text
push_out(curve):
    repeat at most 200 times:
        if the curve does not cross any box: stop (repaired)
        if the penalty has not dropped by 0.1% in the last 40 steps: stop (stalled; repair only)
        push_step(curve)

push_step(curve):
    find the samples of the curve inside the boxes (expanded by the margin)
    group the touching boxes into clusters (the room's outer walls are left out)
    for each cluster the curve enters:
        escape across the direction the curve crosses it, on the side with the smallest total distance
    move P1..P4 so the samples follow their escapes (least squares, at most 0.5 per step)
```

The push-out is local: it only follows the escapes of the current crossings and has no knowledge of the layout of the room, so it does not always end with a valid curve. It repairs most curves that start near the straight line (47 of 60 in scenario 3) but few random curves (7 of 60).

#### Push-out repair (DE with push-out repair)

Every new candidate is pushed out after the mutation and the crossover, before it competes with its target. The initial population is the straight line plus noise, **not** pushed out: DE starts from curves that cross the boxes. In green, what is added to the pseudocode above; in red, what is replaced (enabled with `--push-init 1.0 --no-seed-push --repair-rate 1.0 --push-patience 40 --push-min-improvement 0.001`):

```diff
- initialize population uniformly inside the scenario's bounding box
+ for each individual in population:
+     individual = straight line from start to goal + random noise
  evaluate length and penalty of every individual

  for generation = 1 to generations:
      for each target in population:
          # 1. Mutation      (unchanged)
          # 2. Crossover     (unchanged)
          # 3. Bounds        (unchanged)
+         trial = push_out(trial)          # stops when repaired, stalled or after 200 steps
          # 4. Selection     (unchanged, Deb's rules)
```

A trial that is not fully repaired still competes: it loses against a valid target, and wins against an invalid one only if its penalty is lower.

#### Push-out seeding (DE with push-out seeding)

The push-out is only used once, to build the initial population: every individual is the straight line plus noise, pushed out of the boxes. From there on it is regular DE. In green, what is added; in red, what is replaced (enabled with `--push-init 1.0`):

```diff
- initialize population uniformly inside the scenario's bounding box
+ for each individual in population:
+     start = straight line from start to goal + random noise
+     individual = push_out(start)         # stops when repaired or after 200 steps
  evaluate length and penalty of every individual

  for generation = 1 to generations:       # unchanged from here on
      for each target in population:
          # 1. Mutation      (unchanged)
          # 2. Crossover     (unchanged)
          # 3. Bounds        (unchanged)
          # 4. Selection     (unchanged, Deb's rules)
```

Here most of the work is done before DE starts: the push-out chooses the route around the obstacles, and DE only shortens the paths a little (with strategy best, scenario 2 goes from 10.705 to 10.694, and with strategy rand not at all).

#### Seeding and repair together

The two uses are independent, so they can also be combined: the initial curves are pushed out (seeding) and every new candidate is pushed out too (repair), enabled with `--push-init 1.0 --repair-rate 1.0 --push-patience 40 --push-min-improvement 0.001`. It is not part of the studies, because it is not expected to help: it should find the same paths as either method alone, at least at the cost of the repair. A single check in scenario 3 confirms it (section 2.2).

## 2. Problem analysis

### 2.1 Parameter analysis: plain DE from a random start

This section evaluates DE on its own: the initial population is drawn at random inside the scenario's bounding box, there is no straight line start and no push-out.

**Setup.** Each parameter is varied **one at a time** around a baseline, keeping the others at their baseline value, and every setting is run with 5 seeds, 300 generations, N = 1000 and ε = e⁻². Every final path is validated with N = 10⁶ and ε = 0.1. The baseline follows common recommendations for DE: DE/rand/1/bin, NP = 10 × the number of variables (8 coordinates, so NP 80), CR 0.9 for problems whose variables interact (moving one control point changes the whole curve), and F 0.7 within the usual range 0.4–1.0. Since strategy best turned out to be better, the whole study is repeated around a second baseline with strategy best (NP 80, F 0.7, CR 0.9). The results depend on the baseline: a one-at-a-time study does not test all the combinations.

**Metrics.** Valid runs and length (validated), and **function evaluations**: one evaluation is the computation of the length and the penalty of one path. A run makes NP evaluations per generation, so NP 40 makes 12 040 evaluations in 300 generations and NP 160 makes 48 160; comparing against evaluations instead of generations is fair between population sizes. "Evaluations to converge" is the number of evaluations until the best length is within 0.1% of the run's final length (measured on the optimization values, N = 1000 and ε = e⁻², so it is also given for runs that fail the validation).

Generated with `python evol-algorithms/parameter_study.py --variant random` and `--variant random-best`.

**Colors in the tables.** The color of a row shows the validity of the setting, i.e. how reliably it reaches a valid path: $\color{red}{\text{red}}$ if none of its runs gives a valid path, $\color{goldenrod}{\text{yellow}}$ if only some of them do, and the normal color if all of them do. (The colors are written in LaTeX: they render in the Markdown preview of VS Code and on GitHub, but not in a plain text editor.)

#### Baseline with strategy rand (NP 80, F 0.7, CR 0.9, rand)

The last row of each table combines the two best values of this study (strategy best and F 0.5).

**Scenario 1**

| Parameter | Value | Valid runs | Best length | Median length | Worst length | Median evaluations to converge | Evaluations per run | Time per run |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| F (scale factor) | 0.5 | 5/5 | 10.3371 | 10.3380 | 10.3454 | 10800 | 24080 | 2.7 s |
| F (scale factor) | 0.7 (baseline) | 5/5 | 10.3480 | 10.3500 | 10.3577 | 18320 | 24080 | 2.6 s |
| F (scale factor) | 0.9 | 5/5 | 10.3695 | 10.3859 | 10.4031 | 20080 | 24080 | 2.6 s |
| CR (crossover rate) | 0.3 | 5/5 | 10.3634 | 10.3784 | 10.3998 | 18160 | 24080 | 2.6 s |
| CR (crossover rate) | 0.5 | 5/5 | 10.3630 | 10.3695 | 10.4110 | 19360 | 24080 | 2.6 s |
| CR (crossover rate) | 0.7 | 5/5 | 10.3687 | 10.3717 | 10.3976 | 19520 | 24080 | 2.6 s |
| CR (crossover rate) | 0.9 (baseline) | 5/5 | 10.3480 | 10.3500 | 10.3577 | 18320 | 24080 | 2.6 s |
| NP (population size) | 40 | 5/5 | 10.3460 | 10.3508 | 10.3552 | 9760 | 12040 | 1.3 s |
| NP (population size) | 80 (baseline) | 5/5 | 10.3480 | 10.3500 | 10.3577 | 18320 | 24080 | 2.6 s |
| NP (population size) | 160 | 5/5 | 10.3455 | 10.3541 | 10.3649 | 38560 | 48160 | 5.3 s |
| strategy | rand (baseline) | 5/5 | 10.3480 | 10.3500 | 10.3577 | 18320 | 24080 | 2.6 s |
| strategy | best | 5/5 | 10.3369 | 10.3377 | 10.3381 | 5040 | 24080 | 3.2 s |
| combination | strategy best + F 0.5 | 5/5 | 10.3331 | 10.3438 | 10.3466 | 2400 | 24080 | 3.2 s |

![scenario 1 tendencies, strategy rand baseline](../report/figures/random/scenario1/tendencies.png)

Convergence against the function evaluations, per parameter (median relative gap to the best length found in any run of the scenario):

![scenario 1 convergence per parameter, strategy rand baseline](../report/figures/random/scenario1/convergence_all.png)

**Scenario 2**

| Parameter | Value | Valid runs | Best length | Median length | Worst length | Median evaluations to converge | Evaluations per run | Time per run |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| F (scale factor) | 0.5 | 5/5 | 10.6984 | 10.7013 | 10.7094 | 17760 | 24080 | 2.8 s |
| $\color{goldenrod}{\text{F (scale factor)}}$ | $\color{goldenrod}{\text{0.7 (baseline)}}$ | $\color{goldenrod}{\text{3/5}}$ | $\color{goldenrod}{\text{11.1910}}$ | $\color{goldenrod}{\text{11.3242}}$ | $\color{goldenrod}{\text{11.3641}}$ | $\color{goldenrod}{\text{23600}}$ | $\color{goldenrod}{\text{24080}}$ | $\color{goldenrod}{\text{2.9 s}}$ |
| $\color{goldenrod}{\text{F (scale factor)}}$ | $\color{goldenrod}{\text{0.9}}$ | $\color{goldenrod}{\text{4/5}}$ | $\color{goldenrod}{\text{14.4939}}$ | $\color{goldenrod}{\text{16.3034}}$ | $\color{goldenrod}{\text{18.9273}}$ | $\color{goldenrod}{\text{5240}}$ | $\color{goldenrod}{\text{24080}}$ | $\color{goldenrod}{\text{2.9 s}}$ |
| CR (crossover rate) | 0.3 | 5/5 | 11.4850 | 12.2598 | 14.5566 | 9520 | 24080 | 2.9 s |
| CR (crossover rate) | 0.5 | 5/5 | 12.5201 | 14.1067 | 16.2831 | 160 | 24080 | 2.9 s |
| CR (crossover rate) | 0.7 | 5/5 | 13.2352 | 14.5069 | 16.2831 | 17200 | 24080 | 2.9 s |
| $\color{goldenrod}{\text{CR (crossover rate)}}$ | $\color{goldenrod}{\text{0.9 (baseline)}}$ | $\color{goldenrod}{\text{3/5}}$ | $\color{goldenrod}{\text{11.1910}}$ | $\color{goldenrod}{\text{11.3242}}$ | $\color{goldenrod}{\text{11.3641}}$ | $\color{goldenrod}{\text{23600}}$ | $\color{goldenrod}{\text{24080}}$ | $\color{goldenrod}{\text{2.9 s}}$ |
| NP (population size) | 40 | 5/5 | 10.7755 | 11.1959 | 15.0058 | 11680 | 12040 | 1.5 s |
| $\color{goldenrod}{\text{NP (population size)}}$ | $\color{goldenrod}{\text{80 (baseline)}}$ | $\color{goldenrod}{\text{3/5}}$ | $\color{goldenrod}{\text{11.1910}}$ | $\color{goldenrod}{\text{11.3242}}$ | $\color{goldenrod}{\text{11.3641}}$ | $\color{goldenrod}{\text{23600}}$ | $\color{goldenrod}{\text{24080}}$ | $\color{goldenrod}{\text{2.9 s}}$ |
| NP (population size) | 160 | 5/5 | 11.5746 | 14.6750 | 18.2333 | 45280 | 48160 | 5.8 s |
| $\color{goldenrod}{\text{strategy}}$ | $\color{goldenrod}{\text{rand (baseline)}}$ | $\color{goldenrod}{\text{3/5}}$ | $\color{goldenrod}{\text{11.1910}}$ | $\color{goldenrod}{\text{11.3242}}$ | $\color{goldenrod}{\text{11.3641}}$ | $\color{goldenrod}{\text{23600}}$ | $\color{goldenrod}{\text{24080}}$ | $\color{goldenrod}{\text{2.9 s}}$ |
| strategy | best | 5/5 | 10.6952 | 10.6954 | 10.7003 | 12240 | 24080 | 3.2 s |
| $\color{goldenrod}{\text{combination}}$ | $\color{goldenrod}{\text{strategy best + F 0.5}}$ | $\color{goldenrod}{\text{4/5}}$ | $\color{goldenrod}{\text{10.6966}}$ | $\color{goldenrod}{\text{10.6981}}$ | $\color{goldenrod}{\text{10.7001}}$ | $\color{goldenrod}{\text{4080}}$ | $\color{goldenrod}{\text{24080}}$ | $\color{goldenrod}{\text{3.3 s}}$ |

![scenario 2 tendencies, strategy rand baseline](../report/figures/random/scenario2/tendencies.png)

Convergence against the function evaluations, per parameter (median relative gap to the best length found in any run of the scenario):

![scenario 2 convergence per parameter, strategy rand baseline](../report/figures/random/scenario2/convergence_all.png)

**Scenario 3**

| Parameter | Value | Valid runs | Best length | Median length | Worst length | Median evaluations to converge | Evaluations per run | Time per run |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| $\color{red}{\text{F (scale factor)}}$ | $\color{red}{\text{0.5}}$ | $\color{red}{\text{0/5}}$ | $\color{red}{\text{–}}$ | $\color{red}{\text{–}}$ | $\color{red}{\text{–}}$ | $\color{red}{\text{21280}}$ | $\color{red}{\text{24080}}$ | $\color{red}{\text{4.0 s}}$ |
| $\color{red}{\text{F (scale factor)}}$ | $\color{red}{\text{0.7 (baseline)}}$ | $\color{red}{\text{0/5}}$ | $\color{red}{\text{–}}$ | $\color{red}{\text{–}}$ | $\color{red}{\text{–}}$ | $\color{red}{\text{22960}}$ | $\color{red}{\text{24080}}$ | $\color{red}{\text{4.1 s}}$ |
| $\color{red}{\text{F (scale factor)}}$ | $\color{red}{\text{0.9}}$ | $\color{red}{\text{0/5}}$ | $\color{red}{\text{–}}$ | $\color{red}{\text{–}}$ | $\color{red}{\text{–}}$ | $\color{red}{\text{22080}}$ | $\color{red}{\text{24080}}$ | $\color{red}{\text{4.0 s}}$ |
| $\color{goldenrod}{\text{CR (crossover rate)}}$ | $\color{goldenrod}{\text{0.3}}$ | $\color{goldenrod}{\text{2/5}}$ | $\color{goldenrod}{\text{106.1514}}$ | $\color{goldenrod}{\text{109.6654}}$ | $\color{goldenrod}{\text{113.1795}}$ | $\color{goldenrod}{\text{12960}}$ | $\color{goldenrod}{\text{24080}}$ | $\color{goldenrod}{\text{3.9 s}}$ |
| $\color{red}{\text{CR (crossover rate)}}$ | $\color{red}{\text{0.5}}$ | $\color{red}{\text{0/5}}$ | $\color{red}{\text{–}}$ | $\color{red}{\text{–}}$ | $\color{red}{\text{–}}$ | $\color{red}{\text{23160}}$ | $\color{red}{\text{24080}}$ | $\color{red}{\text{3.9 s}}$ |
| $\color{red}{\text{CR (crossover rate)}}$ | $\color{red}{\text{0.7}}$ | $\color{red}{\text{0/5}}$ | $\color{red}{\text{–}}$ | $\color{red}{\text{–}}$ | $\color{red}{\text{–}}$ | $\color{red}{\text{22880}}$ | $\color{red}{\text{24080}}$ | $\color{red}{\text{4.1 s}}$ |
| $\color{red}{\text{CR (crossover rate)}}$ | $\color{red}{\text{0.9 (baseline)}}$ | $\color{red}{\text{0/5}}$ | $\color{red}{\text{–}}$ | $\color{red}{\text{–}}$ | $\color{red}{\text{–}}$ | $\color{red}{\text{22960}}$ | $\color{red}{\text{24080}}$ | $\color{red}{\text{4.1 s}}$ |
| $\color{red}{\text{NP (population size)}}$ | $\color{red}{\text{40}}$ | $\color{red}{\text{0/5}}$ | $\color{red}{\text{–}}$ | $\color{red}{\text{–}}$ | $\color{red}{\text{–}}$ | $\color{red}{\text{11640}}$ | $\color{red}{\text{12040}}$ | $\color{red}{\text{2.1 s}}$ |
| $\color{red}{\text{NP (population size)}}$ | $\color{red}{\text{80 (baseline)}}$ | $\color{red}{\text{0/5}}$ | $\color{red}{\text{–}}$ | $\color{red}{\text{–}}$ | $\color{red}{\text{–}}$ | $\color{red}{\text{22960}}$ | $\color{red}{\text{24080}}$ | $\color{red}{\text{4.1 s}}$ |
| $\color{red}{\text{NP (population size)}}$ | $\color{red}{\text{160}}$ | $\color{red}{\text{0/5}}$ | $\color{red}{\text{–}}$ | $\color{red}{\text{–}}$ | $\color{red}{\text{–}}$ | $\color{red}{\text{43680}}$ | $\color{red}{\text{48160}}$ | $\color{red}{\text{8.8 s}}$ |
| $\color{red}{\text{strategy}}$ | $\color{red}{\text{rand (baseline)}}$ | $\color{red}{\text{0/5}}$ | $\color{red}{\text{–}}$ | $\color{red}{\text{–}}$ | $\color{red}{\text{–}}$ | $\color{red}{\text{22960}}$ | $\color{red}{\text{24080}}$ | $\color{red}{\text{4.1 s}}$ |
| $\color{goldenrod}{\text{strategy}}$ | $\color{goldenrod}{\text{best}}$ | $\color{goldenrod}{\text{1/5}}$ | $\color{goldenrod}{\text{104.7667}}$ | $\color{goldenrod}{\text{104.7667}}$ | $\color{goldenrod}{\text{104.7667}}$ | $\color{goldenrod}{\text{19280}}$ | $\color{goldenrod}{\text{24080}}$ | $\color{goldenrod}{\text{4.3 s}}$ |
| $\color{goldenrod}{\text{combination}}$ | $\color{goldenrod}{\text{strategy best + F 0.5}}$ | $\color{goldenrod}{\text{2/5}}$ | $\color{goldenrod}{\text{16.9708}}$ | $\color{goldenrod}{\text{16.9838}}$ | $\color{goldenrod}{\text{16.9968}}$ | $\color{goldenrod}{\text{8920}}$ | $\color{goldenrod}{\text{24080}}$ | $\color{goldenrod}{\text{3.7 s}}$ |

![scenario 3 tendencies, strategy rand baseline](../report/figures/random/scenario3/tendencies.png)

Convergence against the function evaluations, per parameter (median relative gap to the best length found in any run of the scenario):

![scenario 3 convergence per parameter, strategy rand baseline](../report/figures/random/scenario3/convergence_all.png)

Best path of all the runs of each scenario (with strategy rand as the baseline):

![best paths, strategy rand baseline](../report/figures/random/best_paths.png)

#### Baseline with strategy best (NP 80, F 0.7, CR 0.9, best)

**Scenario 1**

| Parameter | Value | Valid runs | Best length | Median length | Worst length | Median evaluations to converge | Evaluations per run | Time per run |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| F (scale factor) | 0.5 | 5/5 | 10.3331 | 10.3438 | 10.3466 | 2400 | 24080 | 3.2 s |
| F (scale factor) | 0.7 (baseline) | 5/5 | 10.3369 | 10.3377 | 10.3381 | 5040 | 24080 | 3.2 s |
| F (scale factor) | 0.9 | 5/5 | 10.3369 | 10.3419 | 10.3496 | 13520 | 24080 | 3.1 s |
| CR (crossover rate) | 0.3 | 5/5 | 10.3562 | 10.3693 | 10.3762 | 10320 | 24080 | 3.1 s |
| CR (crossover rate) | 0.5 | 5/5 | 10.3455 | 10.3534 | 10.3582 | 17520 | 24080 | 3.1 s |
| CR (crossover rate) | 0.7 | 5/5 | 10.3458 | 10.3464 | 10.3502 | 13600 | 24080 | 3.1 s |
| CR (crossover rate) | 0.9 (baseline) | 5/5 | 10.3369 | 10.3377 | 10.3381 | 5040 | 24080 | 3.2 s |
| NP (population size) | 40 | 5/5 | 10.3399 | 10.3455 | 10.3510 | 2480 | 12040 | 1.6 s |
| NP (population size) | 80 (baseline) | 5/5 | 10.3369 | 10.3377 | 10.3381 | 5040 | 24080 | 3.2 s |
| NP (population size) | 160 | 5/5 | 10.3369 | 10.3380 | 10.3453 | 10240 | 48160 | 6.3 s |
| strategy | rand | 5/5 | 10.3480 | 10.3500 | 10.3577 | 18320 | 24080 | 2.7 s |
| strategy | best (baseline) | 5/5 | 10.3369 | 10.3377 | 10.3381 | 5040 | 24080 | 3.2 s |

![scenario 1 tendencies, strategy best baseline](../report/figures/random-best/scenario1/tendencies.png)

Convergence against the function evaluations, per parameter (median relative gap to the best length found in any run of the scenario):

![scenario 1 convergence per parameter, strategy best baseline](../report/figures/random-best/scenario1/convergence_all.png)

**Scenario 2**

| Parameter | Value | Valid runs | Best length | Median length | Worst length | Median evaluations to converge | Evaluations per run | Time per run |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| $\color{goldenrod}{\text{F (scale factor)}}$ | $\color{goldenrod}{\text{0.5}}$ | $\color{goldenrod}{\text{4/5}}$ | $\color{goldenrod}{\text{10.6966}}$ | $\color{goldenrod}{\text{10.6981}}$ | $\color{goldenrod}{\text{10.7001}}$ | $\color{goldenrod}{\text{4080}}$ | $\color{goldenrod}{\text{24080}}$ | $\color{goldenrod}{\text{3.2 s}}$ |
| F (scale factor) | 0.7 (baseline) | 5/5 | 10.6952 | 10.6954 | 10.7003 | 12240 | 24080 | 3.2 s |
| F (scale factor) | 0.9 | 5/5 | 10.7079 | 10.7318 | 10.7379 | 22320 | 24080 | 3.3 s |
| CR (crossover rate) | 0.3 | 5/5 | 10.8050 | 10.8630 | 10.9492 | 20560 | 24080 | 3.3 s |
| CR (crossover rate) | 0.5 | 5/5 | 10.7651 | 10.7698 | 10.8235 | 21600 | 24080 | 3.3 s |
| CR (crossover rate) | 0.7 | 5/5 | 10.7047 | 10.7193 | 10.7625 | 22880 | 24080 | 3.2 s |
| CR (crossover rate) | 0.9 (baseline) | 5/5 | 10.6952 | 10.6954 | 10.7003 | 12240 | 24080 | 3.2 s |
| NP (population size) | 40 | 5/5 | 10.6965 | 10.6978 | 10.7021 | 5280 | 12040 | 1.6 s |
| NP (population size) | 80 (baseline) | 5/5 | 10.6952 | 10.6954 | 10.7003 | 12240 | 24080 | 3.2 s |
| NP (population size) | 160 | 5/5 | 10.6943 | 10.6995 | 10.7021 | 23680 | 48160 | 6.8 s |
| $\color{goldenrod}{\text{strategy}}$ | $\color{goldenrod}{\text{rand}}$ | $\color{goldenrod}{\text{3/5}}$ | $\color{goldenrod}{\text{11.1910}}$ | $\color{goldenrod}{\text{11.3242}}$ | $\color{goldenrod}{\text{11.3641}}$ | $\color{goldenrod}{\text{23600}}$ | $\color{goldenrod}{\text{24080}}$ | $\color{goldenrod}{\text{2.9 s}}$ |
| strategy | best (baseline) | 5/5 | 10.6952 | 10.6954 | 10.7003 | 12240 | 24080 | 3.2 s |

![scenario 2 tendencies, strategy best baseline](../report/figures/random-best/scenario2/tendencies.png)

Convergence against the function evaluations, per parameter (median relative gap to the best length found in any run of the scenario):

![scenario 2 convergence per parameter, strategy best baseline](../report/figures/random-best/scenario2/convergence_all.png)

**Scenario 3**

| Parameter | Value | Valid runs | Best length | Median length | Worst length | Median evaluations to converge | Evaluations per run | Time per run |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| $\color{goldenrod}{\text{F (scale factor)}}$ | $\color{goldenrod}{\text{0.5}}$ | $\color{goldenrod}{\text{2/5}}$ | $\color{goldenrod}{\text{16.9708}}$ | $\color{goldenrod}{\text{16.9838}}$ | $\color{goldenrod}{\text{16.9968}}$ | $\color{goldenrod}{\text{8920}}$ | $\color{goldenrod}{\text{24080}}$ | $\color{goldenrod}{\text{3.8 s}}$ |
| $\color{goldenrod}{\text{F (scale factor)}}$ | $\color{goldenrod}{\text{0.7 (baseline)}}$ | $\color{goldenrod}{\text{1/5}}$ | $\color{goldenrod}{\text{104.7667}}$ | $\color{goldenrod}{\text{104.7667}}$ | $\color{goldenrod}{\text{104.7667}}$ | $\color{goldenrod}{\text{19280}}$ | $\color{goldenrod}{\text{24080}}$ | $\color{goldenrod}{\text{4.3 s}}$ |
| $\color{red}{\text{F (scale factor)}}$ | $\color{red}{\text{0.9}}$ | $\color{red}{\text{0/5}}$ | $\color{red}{\text{–}}$ | $\color{red}{\text{–}}$ | $\color{red}{\text{–}}$ | $\color{red}{\text{11280}}$ | $\color{red}{\text{24080}}$ | $\color{red}{\text{4.6 s}}$ |
| $\color{goldenrod}{\text{CR (crossover rate)}}$ | $\color{goldenrod}{\text{0.3}}$ | $\color{goldenrod}{\text{1/5}}$ | $\color{goldenrod}{\text{12.7081}}$ | $\color{goldenrod}{\text{12.7081}}$ | $\color{goldenrod}{\text{12.7081}}$ | $\color{goldenrod}{\text{22000}}$ | $\color{goldenrod}{\text{24080}}$ | $\color{goldenrod}{\text{4.7 s}}$ |
| $\color{goldenrod}{\text{CR (crossover rate)}}$ | $\color{goldenrod}{\text{0.5}}$ | $\color{goldenrod}{\text{1/5}}$ | $\color{goldenrod}{\text{75.9542}}$ | $\color{goldenrod}{\text{75.9542}}$ | $\color{goldenrod}{\text{75.9542}}$ | $\color{goldenrod}{\text{22080}}$ | $\color{goldenrod}{\text{24080}}$ | $\color{goldenrod}{\text{4.6 s}}$ |
| $\color{red}{\text{CR (crossover rate)}}$ | $\color{red}{\text{0.7}}$ | $\color{red}{\text{0/5}}$ | $\color{red}{\text{–}}$ | $\color{red}{\text{–}}$ | $\color{red}{\text{–}}$ | $\color{red}{\text{23840}}$ | $\color{red}{\text{24080}}$ | $\color{red}{\text{4.7 s}}$ |
| $\color{goldenrod}{\text{CR (crossover rate)}}$ | $\color{goldenrod}{\text{0.9 (baseline)}}$ | $\color{goldenrod}{\text{1/5}}$ | $\color{goldenrod}{\text{104.7667}}$ | $\color{goldenrod}{\text{104.7667}}$ | $\color{goldenrod}{\text{104.7667}}$ | $\color{goldenrod}{\text{19280}}$ | $\color{goldenrod}{\text{24080}}$ | $\color{goldenrod}{\text{4.3 s}}$ |
| $\color{goldenrod}{\text{NP (population size)}}$ | $\color{goldenrod}{\text{40}}$ | $\color{goldenrod}{\text{2/5}}$ | $\color{goldenrod}{\text{27.0465}}$ | $\color{goldenrod}{\text{27.0927}}$ | $\color{goldenrod}{\text{27.1389}}$ | $\color{goldenrod}{\text{7060}}$ | $\color{goldenrod}{\text{12040}}$ | $\color{goldenrod}{\text{2.0 s}}$ |
| $\color{goldenrod}{\text{NP (population size)}}$ | $\color{goldenrod}{\text{80 (baseline)}}$ | $\color{goldenrod}{\text{1/5}}$ | $\color{goldenrod}{\text{104.7667}}$ | $\color{goldenrod}{\text{104.7667}}$ | $\color{goldenrod}{\text{104.7667}}$ | $\color{goldenrod}{\text{19280}}$ | $\color{goldenrod}{\text{24080}}$ | $\color{goldenrod}{\text{4.3 s}}$ |
| $\color{goldenrod}{\text{NP (population size)}}$ | $\color{goldenrod}{\text{160}}$ | $\color{goldenrod}{\text{3/5}}$ | $\color{goldenrod}{\text{11.5775}}$ | $\color{goldenrod}{\text{11.5839}}$ | $\color{goldenrod}{\text{11.6289}}$ | $\color{goldenrod}{\text{37120}}$ | $\color{goldenrod}{\text{48160}}$ | $\color{goldenrod}{\text{8.4 s}}$ |
| $\color{red}{\text{strategy}}$ | $\color{red}{\text{rand}}$ | $\color{red}{\text{0/5}}$ | $\color{red}{\text{–}}$ | $\color{red}{\text{–}}$ | $\color{red}{\text{–}}$ | $\color{red}{\text{22960}}$ | $\color{red}{\text{24080}}$ | $\color{red}{\text{4.2 s}}$ |
| $\color{goldenrod}{\text{strategy}}$ | $\color{goldenrod}{\text{best (baseline)}}$ | $\color{goldenrod}{\text{1/5}}$ | $\color{goldenrod}{\text{104.7667}}$ | $\color{goldenrod}{\text{104.7667}}$ | $\color{goldenrod}{\text{104.7667}}$ | $\color{goldenrod}{\text{19280}}$ | $\color{goldenrod}{\text{24080}}$ | $\color{goldenrod}{\text{4.3 s}}$ |

![scenario 3 tendencies, strategy best baseline](../report/figures/random-best/scenario3/tendencies.png)

Convergence against the function evaluations, per parameter (median relative gap to the best length found in any run of the scenario):

![scenario 3 convergence per parameter, strategy best baseline](../report/figures/random-best/scenario3/convergence_all.png)

Best path of all the runs of each scenario (with strategy best as the baseline):

![best paths, strategy best baseline](../report/figures/random-best/best_paths.png)

#### Discussion

- **Strategy best is the most important choice.** With strategy rand, scenario 2 is valid in only 3 of 5 runs at the baseline, and most settings stay in long routes (medians 11.2–16.3). With strategy best, every setting is valid in (almost) every run of scenarios 1 and 2, with lengths 10.33–10.38 and 10.69–10.95. It also converges faster: in scenario 1, 5 040 evaluations against 18 320. These scenarios have few routes, so concentrating the search around the best path pays off.
- **F:** with strategy rand, F 0.5 is clearly the best value (scenario 2: valid in every run at 10.70, against 3/5 at 11.32 for F 0.7). With strategy best, F 0.5 and 0.7 are similar and F 0.9 is worse. Smaller steps help because the short paths run close to the boxes, where large steps usually cut into one.
- **CR:** the baseline 0.9 is the best value with both strategies in scenarios 1 and 2. Lower values change fewer coordinates per candidate, and since all the control points interact, the population improves more slowly and often stays in longer routes (scenario 2 with strategy rand: medians 12.3–14.5 for CR 0.3–0.7).
- **NP:** in scenarios 1 and 2, NP 40 gives about the same lengths as NP 80 with half the evaluations, and NP 160 does not improve them with twice the evaluations. Scenario 3 is the exception below, where only NP 160 (with strategy best) succeeds.
- **Combining the best values** (strategy best + F 0.5) gives the fastest convergence in scenarios 1 and 2 (2 400 and 4 080 evaluations), but not shorter paths than strategy best alone, and it is valid in only 4 of 5 runs of scenario 2.
- **Scenario 3: only strategy best with a large population reaches the short route from a random start.**
  - **With strategy rand, no setting reaches it.** Only CR 0.3 gives valid paths (2 of 5 runs), and they are long detours (106–113). Most runs do find paths without collisions during the optimization, but they are long detours around the obstacle field that then fail the validation: with N = 1000 samples over such long curves, the samples are too far apart to detect where the curve clips a box.
  - **With strategy best and NP 160, 3 of 5 runs give a valid path** (11.5775–11.6289) through the same corridor as the push-out solutions (figure above). Every other setting either fails or finds long detours (12.7–104.8).
  - **It takes the combination of both:** NP 160 with strategy rand fails, and strategy best with NP 80 only finds a detour (104.8). The one-at-a-time study around strategy rand could therefore not reveal it; it only appeared when the study was repeated around strategy best.
  - **A possible explanation** (not measured): a larger random population makes it more likely that a few initial curves lie near the corridor, and strategy best then concentrates the whole search around the best of them before a long detour can take over. With strategy rand the population drifts as a whole and the detours win; with strategy best and NP 80 there are too few initial curves, and the search commits to whatever is best first, usually a detour.
  - **Cost and reliability:** it needs twice the evaluations (48 160), and 2 of the 5 runs never become valid. With only 5 runs the success rate is uncertain and should be confirmed with more seeds.
  - **Without the margin (ε = 0) it does not find the narrow route either.** With ε = 0 (and N = 2000, since without margin the paths run right against the box corners) the gaps between the clusters open, and a nearly straight route of length about 10.05 becomes possible: the push-out methods find it. Plain DE with strategy best and NP 160 becomes collision-free early in all 5 runs (generations 1–10), and 4 of them are valid at ε = 0 when validated with N = 10⁶ (the fifth, 11.28, grazes a box corner by a penalty of 5·10⁻¹⁰). But they stay in the same region below the straight line, with lengths 11.01–11.77 (and one detour of 41.2), not in the narrow route. As expected, none of them is valid with the required ε = 0.1. The narrow route is too thin a region of the search space to be found by random sampling, even when it is open.

#### Scenario 3 without margin (ε = 0)

With ε = 0 the gaps between the clusters open, and a nearly straight route becomes possible. Plain DE with the setting that solves scenario 3 (strategy best, NP 160, F 0.7, CR 0.9), random start, 300 generations, N = 2000 (without margin the paths run right against the box corners, and 1000 samples miss the clips between them), 5 seeds. Every path is validated with N = 10⁶, at ε = 0 and at the required ε = 0.1:

| Seed | Length | First collision-free generation | Valid at ε = 0 | Valid at ε = 0.1 |
| --- | --- | --- | --- | --- |
| 1 | 11.2787 | 2 | $\color{goldenrod}{\text{no (grazes a corner, penalty 4.9e-10)}}$ | $\color{red}{\text{no (penalty 5.4e-5)}}$ |
| 2 | 11.7672 | 6 | yes | $\color{red}{\text{no (penalty 5.9e-6)}}$ |
| 3 | 41.1659 | 10 | yes | $\color{red}{\text{no (penalty 3.5e-6)}}$ |
| 4 | 11.2874 | 6 | yes | $\color{red}{\text{no (penalty 4.7e-5)}}$ |
| 5 | 11.0056 | 1 | yes | $\color{red}{\text{no (penalty 1.1e-5)}}$ |

![scenario 3 without margin: plain DE paths and the narrow route](../report/figures/random-best/scenario3/eps0_np160.png)

The dashed line is the narrow route found by the push-out at ε = 0 (length 10.06, DE with push-out seeding). Plain DE does not find it: its paths are collision-free early, but they go around the obstacles below the straight line (11.01–11.77), or far around them (seed 3). Without the margin the boxes are smaller, so these paths are shorter than with the margin (11.58), but they are not in the narrow route, which is too thin a region of the search space to be found by random sampling. As expected, no path is valid with the required ε = 0.1.

### 2.2 With and without the push-out

The three methods (plain DE, push-out repair and push-out seeding, see section 1.9) are compared with three DE settings: the strategy rand baseline (NP 80), strategy best (NP 80), and strategy best with NP 160, the setting that lets plain DE solve scenario 3 (section 2.1). F 0.7 and CR 0.9 in all of them; 5 seeds, 300 generations, N = 1000 and ε = e⁻², every final path validated with N = 10⁶ and ε = 0.1. The function evaluations include the penalty computations of the push-out (two per push step), so the cost of the push-out is part of the comparison. Generated with `python evol-algorithms/pushout_comparison.py`. The colors of the rows show the validity, as in section 2.1.

**Scenario 1**

| DE setting | Method | Valid runs | Best length | Median length | Worst length | Median evaluations to converge | Evaluations per run | Time per run |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| rand, NP 80 | plain DE | 5/5 | 10.3480 | 10.3500 | 10.3577 | 18320 | 24080 | 2.6 s |
| rand, NP 80 | push-out repair | 5/5 | 10.3364 | 10.3381 | 10.3397 | 87914 | 496624 | 80.1 s |
| rand, NP 80 | push-out seeding | 5/5 | 10.3390 | 10.3420 | 10.3461 | 15356 | 26420 | 3.0 s |
| best, NP 80 | plain DE | 5/5 | 10.3369 | 10.3377 | 10.3381 | 5040 | 24080 | 3.0 s |
| best, NP 80 | push-out repair | 5/5 | 10.3371 | 10.3377 | 10.3382 | 23998 | 287454 | 42.8 s |
| best, NP 80 | push-out seeding | 5/5 | 10.3370 | 10.3377 | 10.3396 | 6655 | 26420 | 3.4 s |
| best, NP 160 | plain DE | 5/5 | 10.3369 | 10.3380 | 10.3453 | 10240 | 48160 | 6.3 s |
| best, NP 160 | push-out repair | 5/5 | 10.3372 | 10.3377 | 10.3384 | 35770 | 651486 | 96.9 s |
| best, NP 160 | push-out seeding | 5/5 | 10.3375 | 10.3377 | 10.3382 | 11452 | 51612 | 6.9 s |

![scenario 1 convergence with and without the push-out](../report/figures/pushout/scenario1/convergence.png)

![scenario 1 best path of each method](../report/figures/pushout/scenario1/best_paths.png)

**Scenario 2**

| DE setting | Method | Valid runs | Best length | Median length | Worst length | Median evaluations to converge | Evaluations per run | Time per run |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| $\color{goldenrod}{\text{rand, NP 80}}$ | $\color{goldenrod}{\text{plain DE}}$ | $\color{goldenrod}{\text{3/5}}$ | $\color{goldenrod}{\text{11.1910}}$ | $\color{goldenrod}{\text{11.3242}}$ | $\color{goldenrod}{\text{11.3641}}$ | $\color{goldenrod}{\text{23600}}$ | $\color{goldenrod}{\text{24080}}$ | $\color{goldenrod}{\text{2.8 s}}$ |
| rand, NP 80 | push-out repair | 5/5 | 10.7007 | 10.7036 | 10.7037 | 61342 | 288869 | 47.8 s |
| rand, NP 80 | push-out seeding | 5/5 | 10.7068 | 10.7105 | 10.7254 | 3287 | 27287 | 3.4 s |
| best, NP 80 | plain DE | 5/5 | 10.6952 | 10.6954 | 10.7003 | 12240 | 24080 | 3.1 s |
| best, NP 80 | push-out repair | 5/5 | 10.6980 | 10.6987 | 10.7001 | 23598 | 200287 | 30.6 s |
| best, NP 80 | push-out seeding | 5/5 | 10.6972 | 10.6989 | 10.7002 | 10573 | 27287 | 3.8 s |
| best, NP 160 | plain DE | 5/5 | 10.6943 | 10.6995 | 10.7021 | 23680 | 48160 | 6.5 s |
| best, NP 160 | push-out repair | 5/5 | 10.6958 | 10.7001 | 10.7020 | 61654 | 432526 | 74.4 s |
| best, NP 160 | push-out seeding | 5/5 | 10.6983 | 10.6997 | 10.7010 | 23493 | 54494 | 7.7 s |

![scenario 2 convergence with and without the push-out](../report/figures/pushout/scenario2/convergence.png)

![scenario 2 best path of each method](../report/figures/pushout/scenario2/best_paths.png)

**Scenario 3**

| DE setting | Method | Valid runs | Best length | Median length | Worst length | Median evaluations to converge | Evaluations per run | Time per run |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| $\color{red}{\text{rand, NP 80}}$ | $\color{red}{\text{plain DE}}$ | $\color{red}{\text{0/5}}$ | $\color{red}{\text{–}}$ | $\color{red}{\text{–}}$ | $\color{red}{\text{–}}$ | $\color{red}{\text{22960}}$ | $\color{red}{\text{24080}}$ | $\color{red}{\text{4.3 s}}$ |
| rand, NP 80 | push-out repair | 5/5 | 11.5835 | 11.5847 | 11.5888 | 167510 | 265866 | 105.6 s |
| rand, NP 80 | push-out seeding | 5/5 | 11.5922 | 11.6016 | 11.6077 | 30432 | 33783 | 7.3 s |
| $\color{goldenrod}{\text{best, NP 80}}$ | $\color{goldenrod}{\text{plain DE}}$ | $\color{goldenrod}{\text{1/5}}$ | $\color{goldenrod}{\text{104.7667}}$ | $\color{goldenrod}{\text{104.7667}}$ | $\color{goldenrod}{\text{104.7667}}$ | $\color{goldenrod}{\text{19280}}$ | $\color{goldenrod}{\text{24080}}$ | $\color{goldenrod}{\text{4.3 s}}$ |
| best, NP 80 | push-out repair | 5/5 | 11.5769 | 11.5778 | 11.5859 | 43090 | 148884 | 27.3 s |
| best, NP 80 | push-out seeding | 5/5 | 11.5782 | 11.5807 | 11.5846 | 20001 | 33783 | 7.7 s |
| $\color{goldenrod}{\text{best, NP 160}}$ | $\color{goldenrod}{\text{plain DE}}$ | $\color{goldenrod}{\text{3/5}}$ | $\color{goldenrod}{\text{11.5775}}$ | $\color{goldenrod}{\text{11.5839}}$ | $\color{goldenrod}{\text{11.6289}}$ | $\color{goldenrod}{\text{37120}}$ | $\color{goldenrod}{\text{48160}}$ | $\color{goldenrod}{\text{8.3 s}}$ |
| best, NP 160 | push-out repair | 5/5 | 11.5772 | 11.5791 | 11.5823 | 85571 | 321486 | 63.8 s |
| best, NP 160 | push-out seeding | 5/5 | 11.5786 | 11.5791 | 11.5798 | 39722 | 66614 | 15.3 s |

Median gap to the best length found in any run, against the function evaluations (log scale), for each DE setting:

![scenario 3 convergence with and without the push-out](../report/figures/pushout/scenario3/convergence.png)

Best path of each method (plain DE, push-out repair and push-out seeding): the shortest valid path of its 15 runs (3 DE settings × 5 seeds), with the DE setting and seed in the title of each panel:

![scenario 3 best path of each method](../report/figures/pushout/scenario3/best_paths.png)

| Panel | Method | DE setting | Seed | Length (validated) |
| --- | --- | --- | --- | --- |
| left | plain DE (random start, no push-out) | strategy best, NP 160 | 1 | 11.5775 |
| middle | push-out repair (straight line start, not pushed out; every new candidate pushed out) | strategy best, NP 80 | 3 | 11.5769 |
| right | push-out seeding (straight line start, pushed out; then regular DE) | strategy best, NP 80 | 3 | 11.5782 |

The seed is the number that initializes the random numbers of a run: every setting is run 5 times, with seeds 1 to 5, so "seed 3" is the third of those 5 runs (not the attempt in which a solution was found: every run is complete, and the panel shows the one that ended shortest). The same seed and options always give exactly the same run. The three methods end in the same corridor below the straight line, with lengths within 0.0013 of each other.

#### Discussion

- **In scenario 3 the push-out makes DE reliable.** Both push-out methods give a valid path in every run with every DE setting (5/5 in all six rows), while plain DE succeeds only with strategy best and NP 160, in 3 of 5 runs. When they succeed, all three methods end in the same corridor below the straight line (figure above) with nearly the same length: the best paths measure 11.5769 (repair), 11.5775 (plain DE) and 11.5782 (seeding).
- **In scenarios 1 and 2 the push-out only matters with strategy rand.** With strategy rand, plain DE is valid in only 3 of 5 runs of scenario 2 (median 11.32), and both push-out methods fix it (10.70–10.71). With strategy best, plain DE is already as good as the push-out methods (scenario 1: median 10.3377 for all three; scenario 2: 10.6954 against 10.6987–10.6989) at a fraction of the cost.
- **Repair is the most expensive method.** Every new candidate is pushed out, and every push step costs two penalty computations, so repair makes 150 000–650 000 evaluations per run, 6–25 times more than plain DE (24 080–48 160), and takes 27–106 s per run in scenario 3 against 4–8 s. Seeding only pushes out the initial population once: it adds 2 000–10 000 evaluations (26 420–66 614 in total) and takes 7–15 s in scenario 3.
- **Seeding converges fastest.** In the convergence figure, seeding (green) reaches the smallest gap with the fewest evaluations in every setting: with strategy best and NP 80 it reaches the best length at about 23 000 evaluations, while repair (orange) needs about 65 000. With strategy best and NP 160, plain DE (blue) converges as fast as seeding once it finds the corridor, but only in 3 of the 5 runs.
- **Strategy best is also the better choice with the push-out.** In scenario 3 it gives shorter paths than strategy rand with both methods (repair: median 11.5778 against 11.5847; seeding: 11.5807 against 11.6016), and makes repair much cheaper (149 000 evaluations and 27 s per run, against 266 000 and 106 s), because the population converges faster and the candidates need fewer push steps.
- **Best method:** push-out seeding with strategy best and NP 80 gives a valid path in every run of every scenario, within 0.03% of the best length found in scenario 3 (11.5782–11.5846), at a cost close to plain DE (33 783 evaluations, about 8 s). Push-out repair with strategy best finds the shortest path (11.5769) but needs about 4 times more evaluations. Plain DE with strategy best and NP 160 is the best option without the push-out, but it fails in 2 of 5 runs of scenario 3.
- **Seeding and repair together** (section 1.9), checked only in scenario 3 with strategy best and NP 80: valid in all 5 runs, 11.5762–11.5783 (median 11.5776), with 157 864 evaluations and 33 s per run. The paths are as short as with repair alone (median 11.5778), with a slightly smaller spread, and the cost is that of the repair, about 4.7 times the evaluations of seeding alone, so the combination brings no practical gain.
- **Note on the times:** the times depend on the machine and on its load (two repair runs of scenario 3 took 145–167 s while other programs were running, against 65–79 s for the other three), so the function evaluations are the more reliable measure of the cost.

## 3. Design choices

Each design choice of the push-out is switched off in turn on the best method of section 2.2 (push-out seeding, strategy best, NP 80, F 0.7, CR 0.9, 300 generations, N = 1000, ε = e⁻²), with plain DE (same DE setting, no push-out) as a reference. Two measurements in every scenario: the push-out alone on the same 60 starting curves that the seeding uses (how many it repairs, how long the repaired paths are, and its cost), and DE with each variant (5 seeds, validated with N = 10⁶ and ε = 0.1). Generated with `python evol-algorithms/design_choices.py`.

### 3.1 Clusters in the push-out

**Push-out alone**, from the straight line plus noise:

**Scenario 1**

| Push-out | Repaired | Median length of the repaired | Mean push steps | Time per curve |
| --- | --- | --- | --- | --- |
| straight line start, clusters | 60/60 | 10.694 | 8 | 3 ms |
| straight line start, box by box | 60/60 | 10.694 | 8 | 2 ms |

**Scenario 2**

| Push-out | Repaired | Median length of the repaired | Mean push steps | Time per curve |
| --- | --- | --- | --- | --- |
| straight line start, clusters | 60/60 | 11.144 | 19 | 7 ms |
| straight line start, box by box | 60/60 | 11.144 | 19 | 5 ms |

**Scenario 3**

| Push-out | Repaired | Median length of the repaired | Mean push steps | Time per curve |
| --- | --- | --- | --- | --- |
| $\color{goldenrod}{\text{straight line start, clusters}}$ | $\color{goldenrod}{\text{47/60}}$ | $\color{goldenrod}{\text{12.411}}$ | $\color{goldenrod}{\text{75}}$ | $\color{goldenrod}{\text{60 ms}}$ |
| $\color{goldenrod}{\text{straight line start, box by box}}$ | $\color{goldenrod}{\text{1/60}}$ | $\color{goldenrod}{\text{12.203}}$ | $\color{goldenrod}{\text{197}}$ | $\color{goldenrod}{\text{97 ms}}$ |

**DE with push-out seeding:**

**Scenario 1**

| Variant | Valid runs | Best length | Median length | Worst length | Median evaluations to converge | Evaluations per run | Time per run |
| --- | --- | --- | --- | --- | --- | --- | --- |
| clusters, straight line start (the method) | 5/5 | 10.3370 | 10.3377 | 10.3396 | 6655 | 26420 | 3.4 s |
| box by box | 5/5 | 10.3370 | 10.3377 | 10.3396 | 6655 | 26420 | 3.4 s |
| plain DE (no push-out) | 5/5 | 10.3369 | 10.3377 | 10.3381 | 5040 | 24080 | 3.1 s |

**Scenario 2**

| Variant | Valid runs | Best length | Median length | Worst length | Median evaluations to converge | Evaluations per run | Time per run |
| --- | --- | --- | --- | --- | --- | --- | --- |
| clusters, straight line start (the method) | 5/5 | 10.6972 | 10.6989 | 10.7002 | 10573 | 27287 | 3.8 s |
| box by box | 5/5 | 10.6972 | 10.6989 | 10.7002 | 10573 | 27287 | 3.6 s |
| plain DE (no push-out) | 5/5 | 10.6952 | 10.6954 | 10.7003 | 12240 | 24080 | 3.2 s |

**Scenario 3**

| Variant | Valid runs | Best length | Median length | Worst length | Median evaluations to converge | Evaluations per run | Time per run |
| --- | --- | --- | --- | --- | --- | --- | --- |
| clusters, straight line start (the method) | 5/5 | 11.5782 | 11.5807 | 11.5846 | 20001 | 33783 | 7.4 s |
| $\color{goldenrod}{\text{box by box}}$ | $\color{goldenrod}{\text{4/5}}$ | $\color{goldenrod}{\text{11.5770}}$ | $\color{goldenrod}{\text{11.5794}}$ | $\color{goldenrod}{\text{16.9552}}$ | $\color{goldenrod}{\text{41185}}$ | $\color{goldenrod}{\text{55705}}$ | $\color{goldenrod}{\text{11.3 s}}$ |
| $\color{goldenrod}{\text{plain DE (no push-out)}}$ | $\color{goldenrod}{\text{1/5}}$ | $\color{goldenrod}{\text{104.7667}}$ | $\color{goldenrod}{\text{104.7667}}$ | $\color{goldenrod}{\text{104.7667}}$ | $\color{goldenrod}{\text{19280}}$ | $\color{goldenrod}{\text{24080}}$ | $\color{goldenrod}{\text{4.1 s}}$ |

- **In scenarios 1 and 2 the clusters change nothing:** both variants give exactly the same results. With the room's walls left out of the grouping, the boxes that the straight line meets are isolated (or form clusters of two that the curve does not cross), so pushing by clusters and box by box is the same.
- **In scenario 3 the clusters are essential for the push-out:** box by box repairs only 1 of 60 curves, against 47 of 60 with clusters. Pushing a curve out of one box moves it into its neighbour, and the push gets stuck until it reaches the limit of 200 steps (mean 197 steps against 75).
- **DE partly compensates:** with box by box, DE still finds a valid path in 4 of 5 runs, from initial curves that are close to the obstacle field but not valid, as plain DE does from the straight line; but one run ends in a detour (16.96), and it needs about twice the evaluations to converge (41 185 against 20 001).

### 3.2 Straight line start

**Push-out alone**, with clusters:

**Scenario 1**

| Push-out | Repaired | Median length of the repaired | Mean push steps | Time per curve |
| --- | --- | --- | --- | --- |
| straight line start, clusters | 60/60 | 10.694 | 8 | 3 ms |
| random start, clusters | 60/60 | 12.005 | 9 | 3 ms |

**Scenario 2**

| Push-out | Repaired | Median length of the repaired | Mean push steps | Time per curve |
| --- | --- | --- | --- | --- |
| straight line start, clusters | 60/60 | 11.144 | 19 | 7 ms |
| $\color{goldenrod}{\text{random start, clusters}}$ | $\color{goldenrod}{\text{41/60}}$ | $\color{goldenrod}{\text{19.711}}$ | $\color{goldenrod}{\text{104}}$ | $\color{goldenrod}{\text{42 ms}}$ |

**Scenario 3**

| Push-out | Repaired | Median length of the repaired | Mean push steps | Time per curve |
| --- | --- | --- | --- | --- |
| $\color{goldenrod}{\text{straight line start, clusters}}$ | $\color{goldenrod}{\text{47/60}}$ | $\color{goldenrod}{\text{12.411}}$ | $\color{goldenrod}{\text{75}}$ | $\color{goldenrod}{\text{60 ms}}$ |
| $\color{goldenrod}{\text{random start, clusters}}$ | $\color{goldenrod}{\text{7/60}}$ | $\color{goldenrod}{\text{15.459}}$ | $\color{goldenrod}{\text{182}}$ | $\color{goldenrod}{\text{180 ms}}$ |

**DE with push-out seeding:**

**Scenario 1**

| Variant | Valid runs | Best length | Median length | Worst length | Median evaluations to converge | Evaluations per run | Time per run |
| --- | --- | --- | --- | --- | --- | --- | --- |
| clusters, straight line start (the method) | 5/5 | 10.3370 | 10.3377 | 10.3396 | 6655 | 26420 | 3.4 s |
| random start | 5/5 | 10.3367 | 10.3382 | 10.3384 | 8752 | 25993 | 3.4 s |
| plain DE (no push-out) | 5/5 | 10.3369 | 10.3377 | 10.3381 | 5040 | 24080 | 3.1 s |

**Scenario 2**

| Variant | Valid runs | Best length | Median length | Worst length | Median evaluations to converge | Evaluations per run | Time per run |
| --- | --- | --- | --- | --- | --- | --- | --- |
| clusters, straight line start (the method) | 5/5 | 10.6972 | 10.6989 | 10.7002 | 10573 | 27287 | 3.8 s |
| random start | 5/5 | 10.6950 | 10.6956 | 10.6993 | 32351 | 41424 | 6.7 s |
| plain DE (no push-out) | 5/5 | 10.6952 | 10.6954 | 10.7003 | 12240 | 24080 | 3.2 s |

**Scenario 3**

| Variant | Valid runs | Best length | Median length | Worst length | Median evaluations to converge | Evaluations per run | Time per run |
| --- | --- | --- | --- | --- | --- | --- | --- |
| clusters, straight line start (the method) | 5/5 | 11.5782 | 11.5807 | 11.5846 | 20001 | 33783 | 7.4 s |
| random start | 5/5 | 11.5867 | 12.6720 | 13.2899 | 31356 | 53409 | 18.8 s |
| $\color{goldenrod}{\text{plain DE (no push-out)}}$ | $\color{goldenrod}{\text{1/5}}$ | $\color{goldenrod}{\text{104.7667}}$ | $\color{goldenrod}{\text{104.7667}}$ | $\color{goldenrod}{\text{104.7667}}$ | $\color{goldenrod}{\text{19280}}$ | $\color{goldenrod}{\text{24080}}$ | $\color{goldenrod}{\text{4.1 s}}$ |

- **Random curves are much harder to repair:** in scenario 3 the push-out repairs 7 of 60 random curves, against 47 of 60 from the straight line, and the repaired ones are longer (median 15.46 against 12.41). Random curves wander through many clusters, and the local push-out cannot untangle them.
- **The straight line start makes scenario 3 reliable and short:** with a random start, DE is still valid in all runs (the few repaired curves are enough), but it often stays in longer routes (median 12.67, worst 13.29, against 11.58 from the straight line), and needs more evaluations (53 409 against 33 783 per run, because pushing out random curves takes more steps).
- **In scenarios 1 and 2 the start barely matters:** the paths are equally short (scenario 2 with a random start is even slightly shorter, 10.6956 against 10.6989, probably because random curves give a more diverse initial population), but the random start costs more evaluations in scenario 2 (41 424 against 27 287).

### 3.3 Faster penalty evaluation

#### Motivation

The penalty of Algorithm 2 compares every sample of the curve against every box, so each evaluation costs N × M comparisons. With N = 1000 samples and the M = 300 boxes of scenario 3, that is 300 000 comparisons per individual, and the optimization evaluates tens of thousands of individuals. The penalty dominates the run time: a 300-generation run on scenario 3 took 154 s, which makes it impractical to run the multiple executions needed to tune the algorithm.

Most of those comparisons are wasted: a given curve only passes near a few boxes, and every box it does not enter contributes exactly 0 to the sum.

#### Idea

We skip the (sample, box) pairs whose penalty is guaranteed to be 0, in two stages.

**1. Convex hull of the control points.** A Bezier curve is a weighted average of its control points, B(t) = Σ b₅,ₖ(t) Pₖ, where the Bernstein weights b₅,ₖ(t) are non-negative and add up to 1. So every point of the curve lies inside the convex hull of P0..P5, and therefore inside their bounding rectangle. A box (expanded by the margin ε) that does not overlap that rectangle cannot be touched by the curve, and is discarded before sampling.

**2. Bounding rectangles of chunks of samples.** The control points can be spread out even when the curve is not, so the first stage alone still kept 190–240 of the 300 boxes in scenario 3. The samples are therefore split into consecutive chunks of 64, and each chunk is only compared against the boxes that overlap the chunk's own bounding rectangle. If a chunk's rectangle does not overlap an expanded box, none of its samples is inside the box, so all their penalties are 0.

Only the remaining (chunk, box) pairs are computed, and the total is still divided by N × M as in equation (4).

The figure shows both stages for the final path of scenario 3 (part 4). Left: the curve stays inside the convex hull of its 6 control points (shaded), and therefore inside their bounding rectangle (dashed); only the 57 boxes that overlap the rectangle (with the margin) are kept, and the other 243 are skipped. Right: the bounding rectangles of the 16 chunks of samples hug the curve, and only 6 boxes overlap one of them, so the penalty is only computed for those 6 boxes, and only for the chunks they overlap.

![The two stages of the faster penalty evaluation](../report/figures/pruning.png)

#### Exactness

The pruning only skips terms that are exactly 0, so it does not approximate anything. We checked it against the original computation on the populations of all three scenarios:

- the largest difference in the penalty was below 10⁻¹⁶ (floating point rounding from summing in a different order)
- no individual changed between feasible and infeasible
- a full Differential Evolution run with the same seed produces exactly the same run with and without pruning: the same best length in every generation, so the same generations and evaluations to converge, in less time (with push-out seeding and strategy best: scenario 2 in 3.6 s instead of 8.2 s, the first 40 generations of scenario 3 in 4.0 s instead of 20.1 s)

#### Results

Time per penalty evaluation (N = 1000, ε = e⁻²), averaged over the initial population and the population after 300 generations (seed 1):

| Scenario | Boxes | Without pruning | With pruning | Speed-up |
| --- | --- | --- | --- | --- |
| 1 | 5 | ~75 µs | ~83 µs | ~0.9× |
| 2 | 18 | ~165–295 µs | ~80 µs | ~2–3.5× |
| 3 | 300 | ~6.2–6.7 ms | ~125–145 µs | ~45–50× |

End-to-end on scenario 3:

| | Without pruning | With pruning |
| --- | --- | --- |
| Plain DE (strategy rand, NP 80), 300 generations (24 080 evaluations) | 154 s | 4.4 s |
| Final validation, N = 10⁶ | 10.5 s | 0.12 s |

The pruning is a pure speed optimization: it does not change which solutions the algorithm finds, and in particular it does not help it find better paths in scenario 3. It can be switched off with `--no-prune` to run the original computation of Algorithm 2.

Pruning pays off when there are many boxes and each curve only passes near a few of them, which is exactly the case of scenario 3. In scenario 1, with only 5 boxes, there is almost nothing to skip and the extra bookkeeping makes it slightly slower, but the difference is a few microseconds per evaluation.

The speed-up does not change the search itself, but it makes it affordable to use larger populations, more generations and several runs per setting: the studies of parts 2 and 3 (about 500 runs) would have taken many hours more without it, mostly in scenario 3.

## 4. Deliverables

The answers to the points of the assignment's "Submission" section, for the best method of section 2.2: **DE/best/1/bin with push-out seeding**, NP 80, F 0.7, CR 0.9, 300 generations, optimization with N = 1000 and ε = e⁻² ≈ 0.135. Every reported length is validated with N = 10⁶ and ε = 0.1. The solutions and figures of this part are generated with `python evol-algorithms/report_experiments.py` into `report/figures/scenarioN/`.

**Who does the work.** This method is chosen because it is the most efficient reliable one: valid in every run of every scenario, at a cost close to plain DE (section 2.2). In it, most of the work is done by the push-out before DE starts: the clusters and the straight line start (part 3) let it choose the route around the obstacles, and DE then shortens the path by 0.5% in scenario 1 (10.379 → 10.325), 0.1% in scenario 2 (10.705 → 10.694) and 1.1% in scenario 3 (11.695 → 11.572), in the runs of point 4.4. DE itself, as a metaheuristic, is evaluated in part 2: alone, from random curves, in section 2.1, and doing the search with the push-out as part of the generation of each candidate (push-out repair) in section 2.2, where it reaches paths as short as these, at about 4 times the cost.

### 4.1 Encoding and constraint handling

- **Encoding:** each individual is the vector of the 8 free coordinates of the control points, `[P1x, P1y, P2x, P2y, P3x, P3y, P4x, P4y]`. P0 = (0, 0) and P5 = (10, 0) are fixed (section 1.2).
- **Bounds [-100, 100]:** repair. Every trial is clipped to the bounds after the crossover, so this constraint can never be violated.
- **Obstacles:** penalty plus Deb's feasibility rules. The penalty is Algorithm 2; the selection compares a trial with its target with Deb's rules (a valid path beats an invalid one, the shorter wins between valid ones, the lower penalty wins between invalid ones), so no penalty weight has to be tuned (section 1.7).
- **Initialization (push-out seeding):** every individual starts from the straight line between start and goal plus noise, pushed out of the boxes (section 1.9). The initial population is therefore already inside the obstacle field and (mostly) valid; from there on it is regular DE.
- **Margin:** the assignment recommends optimizing with a larger margin than the 0.1 of the validation, so that the solution stays valid at the higher resolution. We use ε = e⁻² ≈ 0.135, about 35% larger than 0.1 (section 1.8).

### 4.2 Feasible solution of each scenario

Seed 1, validated with N = 10⁶ and ε = 0.1 (penalty 0 in all three):

| Scenario | Length | P1 | P2 | P3 | P4 |
| --- | --- | --- | --- | --- | --- |
| 1 | 10.3370 | (9.0360, -2.6381) | (-1.8857, 0.5228) | (7.8031, -2.4004) | (5.5271, -1.0934) |
| 2 | 10.6972 | (5.7985, -2.6849) | (2.5585, 0.8281) | (7.5116, -1.3782) | (5.2718, 2.3418) |
| 3 | 11.5807 | (4.7825, -4.1490) | (3.4558, 0.5552) | (9.3705, -3.0577) | (8.9097, -2.6168) |

![scenario 1](../report/figures/scenario1/path.png)
![scenario 2](../report/figures/scenario2/path.png)
![scenario 3](../report/figures/scenario3/path.png)

### 4.3 Choice of parameters: comparison of multiple runs

The parameters were chosen with the studies of parts 2 and 3, all with 5 runs (seeds) per setting:

- **Section 2.1** varies NP, F, CR and the strategy one at a time with plain DE, around two baselines (strategy rand and strategy best). Strategy best is the most important choice: it makes scenarios 1 and 2 valid in (almost) every run and converges several times faster. F 0.5–0.7 and CR 0.9 are the best values; NP 40 is as good as NP 80 at half the cost, except in scenario 3, where only NP 160 lets plain DE find the short route (3 of 5 runs).
- **Section 2.2** compares plain DE, push-out repair and push-out seeding with three DE settings. Push-out seeding with strategy best and NP 80 is valid in every run of every scenario at a cost close to plain DE, which makes it the method of this part.
- **Part 3** shows that the push-out needs its two design choices in scenario 3: the clusters of boxes, and the straight line start.

The 5 runs of the chosen method (from section 2.2):

| Scenario | Valid runs | Best length | Median length | Worst length | Evaluations per run |
| --- | --- | --- | --- | --- | --- |
| 1 | 5/5 | 10.3370 | 10.3377 | 10.3396 | 26 420 |
| 2 | 5/5 | 10.6972 | 10.6989 | 10.7002 | 27 287 |
| 3 | 5/5 | 11.5782 | 11.5807 | 11.5846 | 33 783 |

The spread between the runs is below 0.007 in length: the method converges to the same route whatever the seed.

### 4.4 Progress curves

Best length of the population per generation for the runs of point 4.2 (the best path is valid from generation 0 in all three, thanks to the push-out seeding):

![scenario 1 progress](../report/figures/scenario1/progress.png)
![scenario 2 progress](../report/figures/scenario2/progress.png)
![scenario 3 progress](../report/figures/scenario3/progress.png)

- **Scenario 1:** from 10.379 after the push-out to 10.325 (optimization values, N = 1000, ε = e⁻²); the first improvement comes at generation 13.
- **Scenario 2:** from 10.705 to 10.694; the push-out result is already very close to the final path, and DE first improves it at generation 78.
- **Scenario 3:** from 11.695 to 11.572; the first improvement comes at generation 28, most of the gain happens before generation 80, and small improvements continue until generation 276.

### 4.5 Parameters and convergence speed

The convergence speed of each parameter is analysed in section 2.1 (convergence figures per parameter, against function evaluations, and the tendencies figures) and, for the push-out methods, in section 2.2. In summary:

- **Strategy best** converges several times faster than strategy rand (scenario 1: 5 040 evaluations against 18 320 to converge within 0.1% of the final length, plain DE).
- **F 0.5** converges faster than F 0.7 and 0.9 with strategy rand; with strategy best, F 0.5 and 0.7 are similar.
- **CR below 0.9** slows the convergence, and often stops it in longer routes.
- **NP** scales the cost per generation: against function evaluations, NP 40 converges as fast as NP 80 in scenarios 1 and 2, and NP 160 is slower, except in scenario 3, where it is the only population size that reaches the short route without the push-out.
- **Push-out seeding** converges with the fewest evaluations of the three methods (scenario 3: about 23 000 evaluations to reach the best length with strategy best, against about 65 000 for push-out repair).

**Statistical analysis.** The table gives, for every parameter value of section 2.1 (plain DE, one parameter changed at a time), the function evaluations to converge (until the best length is within 0.1% of the run's final length): mean ± standard deviation over the runs that end with a valid path, with the number of those runs in brackets. Scenario 3 is left out, because most plain DE runs there do not end with a valid path. Generated with `python evol-algorithms/parameter_study.py --statistics`.

| Parameter | Value | Scenario 1, baseline rand | Scenario 2, baseline rand | Scenario 1, baseline best | Scenario 2, baseline best |
| --- | --- | --- | --- | --- | --- |
| F (scale factor) | 0.5 | 10 768 ± 1 059 (5) | 18 400 ± 1 521 (5) | 2 352 ± 968 (5) | 4 040 ± 853 (4) |
| F (scale factor) | 0.7 | 16 880 ± 2 774 (5) | 22 747 ± 1 835 (3) | 5 600 ± 1 107 (5) | 11 168 ± 2 435 (5) |
| F (scale factor) | 0.9 | 18 384 ± 5 274 (5) | 5 420 ± 6 173 (4) | 14 400 ± 2 101 (5) | 22 384 ± 1 267 (5) |
| CR (crossover rate) | 0.3 | 17 936 ± 2 688 (5) | 10 176 ± 7 618 (5) | 10 736 ± 4 406 (5) | 19 776 ± 2 378 (5) |
| CR (crossover rate) | 0.5 | 17 520 ± 5 176 (5) | 1 696 ± 3 479 (5) | 18 064 ± 4 140 (5) | 20 912 ± 1 817 (5) |
| CR (crossover rate) | 0.7 | 20 272 ± 1 677 (5) | 12 560 ± 10 294 (5) | 11 520 ± 3 042 (5) | 22 144 ± 2 009 (5) |
| CR (crossover rate) | 0.9 | 16 880 ± 2 774 (5) | 22 747 ± 1 835 (3) | 5 600 ± 1 107 (5) | 11 168 ± 2 435 (5) |
| NP (population size) | 40 | 9 432 ± 862 (5) | 11 296 ± 1 143 (5) | 2 800 ± 828 (5) | 5 168 ± 946 (5) |
| NP (population size) | 80 | 16 880 ± 2 774 (5) | 22 747 ± 1 835 (3) | 5 600 ± 1 107 (5) | 11 168 ± 2 435 (5) |
| NP (population size) | 160 | 36 928 ± 4 453 (5) | 34 784 ± 20 331 (5) | 10 880 ± 1 764 (5) | 23 808 ± 3 227 (5) |
| strategy | rand | 16 880 ± 2 774 (5) | 22 747 ± 1 835 (3) | 16 880 ± 2 774 (5) | 22 747 ± 1 835 (3) |
| strategy | best | 5 600 ± 1 107 (5) | 11 168 ± 2 435 (5) | 5 600 ± 1 107 (5) | 11 168 ± 2 435 (5) |

- **Strategy is the clearest effect:** strategy best converges with 2–3 times fewer evaluations than strategy rand (scenario 1: 5 600 ± 1 107 against 16 880 ± 2 774; scenario 2: 11 168 ± 2 435 against 22 747 ± 1 835). The difference is several standard deviations, so it is far larger than the variation between runs.
- **F has a clear ordering with strategy best:** 0.5 converges fastest, 0.9 slowest (scenario 1: 2 352, 5 600 and 14 400 evaluations; scenario 2: 4 040, 11 168 and 22 384), again with differences much larger than the standard deviations. With strategy rand, F 0.5 is also the fastest.
- **NP scales the cost:** the evaluations to converge grow roughly in proportion to NP (strategy best, scenario 1: 2 800, 5 600 and 10 880 for NP 40, 80 and 160), i.e. all population sizes need a similar number of generations, so the smaller populations converge with fewer evaluations.
- **CR below 0.9** converges more slowly with strategy best (scenario 1: 10 700–18 100 evaluations against 5 600).
- **Fast is not always good:** a few settings with strategy rand converge with very few evaluations but a very large spread (scenario 2: CR 0.5, 1 696 ± 3 479; F 0.9, 5 420 ± 6 173). Their runs stop improving early in a longer route (medians 14.1 and 16.3 in section 2.1): the convergence is premature, not efficient. The convergence speed must therefore be read together with the final length.
- **Limitation:** with only 5 runs per setting (fewer when some runs are not valid), the standard deviations are rough estimates; only the differences of several standard deviations (strategy, F with strategy best, NP) should be taken as established.

### 4.6 Intermediate solutions

Best path of the population at the start (straight line), after the push-out (generation 0) and at generations 10, 50 and 300 (seed 1):

![scenario 1 intermediate](../report/figures/scenario1/intermediate.png)
![scenario 2 intermediate](../report/figures/scenario2/intermediate.png)
![scenario 3 intermediate](../report/figures/scenario3/intermediate.png)

The push-out makes the big change (from the straight line, which crosses the boxes, to a valid path around them); DE then shortens the same route.

### 4.7 Comparison app

The study above compares methods and parameters with fixed sets of runs. To explore them interactively, the project includes a small desktop app that runs **two cases side by side** on any of the three scenarios and compares them. Its purpose is to let anyone (without reading the code) see how each choice of this document changes the search: the DE parameters (strategy, NP, F, CR, generations, seed, margin ε, N), the use of the push-out (none, repair or seeding), and the design choices of part 3 (initial curves, clusters, pruning). Presets fill the form with the configurations discussed in the document.

Before a run, the drawing of each case previews its settings: the dashed margin around the boxes, a few of its initial curves (grey), and the clusters of touching boxes that the push-out treats as one obstacle (same color):

![The comparison app before a run (preview of the two cases)](../report/figures/app_preview.png)

During the run both cases are animated live (the population in green / red, the best path in blue / orange, and the best length against the function evaluations below). When both finish, the table compares them: validity (N = 10⁶, ε = 0.1), lengths, evaluations, generations and time to converge, totals and the best control points; the better value of each row is marked with a star, and the last column shows the difference A − B (or B − A, clicking its header). Each case runs in its own process, so the times are comparable. With the same options and seed, the app reproduces the runs of this document: below, case A is the method of this part (seed 1, length 11.5807, as in point 4.2) and case B plain DE with strategy best and NP 160 (11.5775, as in section 2.1):

![The comparison app after a run on scenario 3](../report/figures/app.png)

The app is shipped as a zip (`uv run python app/build_zip.py` builds `dist/path-planning-de-comparison-app.zip`, which unzips into a folder with the same name). The receiver only needs [uv](https://docs.astral.sh/uv/): `run.sh` (Linux / macOS) or `run.bat` (Windows) installs Python and the libraries on the first start, and the `README.txt` inside explains every option. From the project it starts with `uv run python app/compare_app.py`.

## 5. Conclusions

- **Strategy best is the key DE choice for this problem.** It makes plain DE reliable in scenarios 1 and 2 and converges several times faster than strategy rand. Among the other parameters, CR 0.9 and F 0.5–0.7 work best, and NP 40–80 is enough except in scenario 3.
- **Scenario 3 needs help to be solved reliably.** Its short route goes through narrow gaps that random curves rarely find. Plain DE reaches it only with strategy best and NP 160, in 3 of 5 runs; with the push-out (repair or seeding) every run reaches it.
- **The push-out works because of two design choices:** grouping touching boxes into clusters, and starting from the straight line. Without either one, it rarely repairs the curves of scenario 3.
- **Final method:** DE/best/1/bin with push-out seeding, NP 80, F 0.7, CR 0.9. It finds a valid path in every run of every scenario, with lengths 10.3370, 10.6972 and 11.5807 (seed 1) and a spread below 0.007 between runs, at a cost close to plain DE.
- **Limitations:** every setting was run with only 5 seeds, the parameter study varies one parameter at a time around two baselines, and the push-out is a local heuristic without a convergence guarantee: it works in the three scenarios of the assignment, but rooms with dead ends or mazes would need a planner aware of the layout of the room.

## 6. How to reproduce

All the commands run from the project root (see `README.md` for the setup with uv):

| Result | Command |
| --- | --- |
| Section 2.1 (parameter study, plain DE) | `uv run python evol-algorithms/parameter_study.py --variant random` and `--variant random-best` |
| Section 2.2 (with and without the push-out) | `uv run python evol-algorithms/pushout_comparison.py` |
| Part 3 (clusters and straight line start) | `uv run python evol-algorithms/design_choices.py` |
| Part 4 (final solutions and figures) | `uv run python evol-algorithms/report_experiments.py` |
| Figure of section 3.3 (pruning) | `uv run python evol-algorithms/pruning_figure.py` |
| Statistical analysis of point 4.5 | `uv run python evol-algorithms/parameter_study.py --statistics` |
| One optimization run | `uv run python evol-algorithms/differential_evolution.py -p scenarios/scenario3.csv --seed 1 --push-init 1.0 --strategy best` |
| Watch a run live | `uv run python evol-algorithms/de_driver.py -p scenarios/scenario3.csv --seed 1 --push-init 1.0 --strategy best` |
| Compare two configurations side by side | `uv run python app/compare_app.py` (or the zip built with `uv run python app/build_zip.py`) |

The studies save every run as it finishes and skip the runs already saved, so they can be interrupted and resumed.
