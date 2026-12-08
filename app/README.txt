Path planning with Differential Evolution - comparison app
==========================================================

Compares two runs of Differential Evolution (DE) side by side on one of the three
scenarios of the assignment: choose the scenario and the options of case A and case B,
press "Run both", and watch both runs live. When both finish, the table at the bottom
compares them; the better value of each row is marked with a star, and the last column shows
the difference A - B (click its header to switch to B - A).


1. Install uv (once)
--------------------

uv installs Python and the libraries the app needs.

  Linux / macOS (terminal):
      curl -LsSf https://astral.sh/uv/install.sh | sh

  Windows (PowerShell):
      powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"

Then open a new terminal.


2. Start the app
----------------

  Linux / macOS:   ./run.sh        (or: sh run.sh)
  Windows:         double-click run.bat

The first start downloads Python and the libraries (about 100 MB, one or two minutes).
Later starts are immediate.


3. Options of each case
-----------------------

Before a run, the drawing of each case previews its settings: the dashed margin ε around the
boxes, a few of its initial curves (grey), and, when the push-out uses clusters, the groups of
touching boxes that it treats as one obstacle (same color). The preview follows the changes in
the form.

  Fill from preset   Fills the initial curves, push-out, strategy and population size with
                     one of the configurations discussed in the document. It only fills the
                     form: every field can still be changed afterwards.
  Push-out           none      regular DE
                     repair    every new candidate is pushed out of the boxes before it competes
                     seeding   only the initial curves are pushed out of the boxes; then regular DE
  Strategy           Which individual the mutation starts from (not how the population starts):
                     rand: a randomly chosen individual (DE/rand/1)
                     best: the best individual (DE/best/1)
  NP                 population size
  F                  scale factor of the mutation
  CR                 crossover rate
  Generations        number of iterations
  Seed               random seed: the same seed and options give the same run
  Margin ε           safety margin around the boxes during the optimization (0 removes it)
  N                  samples of the curve for the length and the penalty

  Design choices (at the end of each case):
  Initial curves     random         random curves inside the scenario
                     straight line  the straight line from start to goal, plus random noise
  Push-out clusters  treat touching boxes as one obstacle in the push-out
  Fast penalty       skip the boxes the curve cannot reach: exactly the same run and results,
                     only faster (same generations and evaluations, less time)

Every final path is validated with N = 1 000 000 samples and margin 0.1, as required by
the assignment, whatever margin was used during the optimization.

Note: the push-out "repair" is much slower than the other options (about one minute per run in
scenario 3), because every new candidate is pushed out of the boxes.
