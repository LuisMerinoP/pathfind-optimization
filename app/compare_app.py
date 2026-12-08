"""Path planning with Differential Evolution: compare two runs side by side.

Choose a scenario and the options of two cases (A and B), press Run, and watch both runs live.
When both finish, the table at the bottom compares them; the better value of each row is marked
with a star. Each case runs in its own process, so their times are comparable.

Usage:
    python app/compare_app.py
"""

import multiprocessing
import queue as queue_module
import sys
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "app"), str(ROOT / "evol-algorithms"), str(ROOT / "scripts")]

import matplotlib  # noqa: E402

matplotlib.use("TkAgg")

import numpy as np  # noqa: E402
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg  # noqa: E402
from matplotlib.collections import LineCollection, PatchCollection  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

from differential_evolution import VALIDATION_MARGIN, DEConfig, init_bounds  # noqa: E402
from pathviz import GOAL, START, bezier, control_points  # noqa: E402
from penalty import Scenario  # noqa: E402
from push_out import STRAIGHT_LINE, box_clusters  # noqa: E402
from worker import Progress, Summary, run_case  # noqa: E402

SCENARIOS = {f"scenario {index}": ROOT / "scenarios" / f"scenario{index}.csv" for index in (1, 2, 3)}
CASES = ("A", "B")
CASE_COLORS = {"A": "C0", "B": "C1"}  # blue and orange, distinct from the green / red of the population
POLL_MS = 150
CURVE_SAMPLES = 150
DEFAULT_MARGIN = DEConfig().margin  # e^-2 exactly, so that the runs match the document
PREVIEW_CURVES = 12  # initial curves drawn in the preview of a case
BOX_FACE = (0.78, 0.78, 0.78, 1.0)

STARTS = ["random", "straight line"]
PUSH_OUTS = ["none", "repair", "seeding"]
REPAIR = {"repair_rate": 1.0, "push_patience": 40, "push_min_improvement": 0.001}


def start_and_push_out(start: str, push_out: str) -> dict:
    """DEConfig options of an initial population (random or straight line plus noise) and a use of the push-out.

    none     no push-out
    repair   every new candidate is pushed out before it competes
    seeding  only the initial curves are pushed out
    """

    line = start == "straight line"
    if push_out == "none":
        return {"push_init": 1.0, "seed_push": False} if line else {}
    if push_out == "repair":
        return {"push_init": 1.0, "seed_push": False, **REPAIR} if line else REPAIR
    return {"push_init": 1.0} if line else {"push_init": 1.0, "seed_start": "random"}

# Presets: configurations discussed in the document. A preset only fills the form; the other
# options keep their values and every field can still be changed.
PRESETS: dict[str, dict] = {
    "Plain DE · rand · NP 80 (baseline)": {"start": "random", "push_out": "none", "strategy": "rand", "population_size": 80},
    "Plain DE · best · NP 160 (best without push-out)": {"start": "random", "push_out": "none", "strategy": "best", "population_size": 160},
    "Push-out repair · best · NP 80": {"start": "straight line", "push_out": "repair", "strategy": "best", "population_size": 80},
    "Push-out seeding · best · NP 80 (best method)": {"start": "straight line", "push_out": "seeding", "strategy": "best", "population_size": 80},
}
DEFAULT_PRESETS = {"A": "Push-out seeding · best · NP 80 (best method)", "B": "Plain DE · best · NP 160 (best without push-out)"}


class CaseForm:
    """The options of one case."""

    def __init__(self, parent: tk.Widget, name: str, on_change):
        self.name = name
        self.frame = ttk.LabelFrame(parent, text=f"Case {name}", padding=6)
        self.variables: dict[str, tk.Variable] = {
            "preset": tk.StringVar(value=DEFAULT_PRESETS[name]),
            "start": tk.StringVar(), "push_out": tk.StringVar(), "strategy": tk.StringVar(),
            "population_size": tk.StringVar(), "scale_factor": tk.StringVar(value="0.7"),
            "crossover_rate": tk.StringVar(value="0.9"), "generations": tk.StringVar(value="300"),
            "seed": tk.StringVar(value="1"), "margin": tk.StringVar(value=str(DEFAULT_MARGIN)),
            "samples": tk.StringVar(value="1000"),
            "push_clusters": tk.BooleanVar(value=True), "prune": tk.BooleanVar(value=True),
        }

        rows = [
            ("Fill from preset", ttk.Combobox(self.frame, textvariable=self.variables["preset"], values=list(PRESETS), state="readonly", width=44)),
            ("Push-out", ttk.Combobox(self.frame, textvariable=self.variables["push_out"], values=PUSH_OUTS, state="readonly", width=30)),
            ("Strategy (mutation base)", ttk.Combobox(self.frame, textvariable=self.variables["strategy"], values=["rand", "best"], state="readonly", width=30)),
            ("NP (population size)", ttk.Entry(self.frame, textvariable=self.variables["population_size"], width=10)),
            ("F (scale factor)", ttk.Entry(self.frame, textvariable=self.variables["scale_factor"], width=10)),
            ("CR (crossover rate)", ttk.Entry(self.frame, textvariable=self.variables["crossover_rate"], width=10)),
            ("Generations", ttk.Entry(self.frame, textvariable=self.variables["generations"], width=10)),
            ("Seed", ttk.Entry(self.frame, textvariable=self.variables["seed"], width=10)),
            ("Margin ε (optimization)", ttk.Entry(self.frame, textvariable=self.variables["margin"], width=20)),
            ("N (samples)", ttk.Entry(self.frame, textvariable=self.variables["samples"], width=10)),
        ]
        for row, (label, widget) in enumerate(rows):
            ttk.Label(self.frame, text=label).grid(row=row, column=0, sticky="w", padx=(0, 6), pady=1)
            widget.grid(row=row, column=1, sticky="w", pady=1)
        rows[0][1].bind("<<ComboboxSelected>>", lambda _event: self.apply_preset())

        # Design choices (section 3 of the document), previewed in the scene of the case
        design = ttk.LabelFrame(self.frame, text="Design choices (previewed in the drawing)", padding=4)
        design.grid(row=len(rows), column=0, columnspan=2, sticky="ew", pady=(6, 0))
        design_rows = [
            ("Initial curves", ttk.Combobox(design, textvariable=self.variables["start"], values=STARTS, state="readonly", width=16)),
            ("Push-out clusters", ttk.Checkbutton(design, variable=self.variables["push_clusters"])),
            ("Fast penalty (pruning)", ttk.Checkbutton(design, variable=self.variables["prune"])),
        ]
        for row, (label, widget) in enumerate(design_rows):
            ttk.Label(design, text=label).grid(row=row, column=0, sticky="w", padx=(0, 6), pady=1)
            widget.grid(row=row, column=1, sticky="w", pady=1)

        self.apply_preset()
        for key in ("start", "push_out", "push_clusters", "prune", "margin", "seed"):
            self.variables[key].trace_add("write", lambda *_args: on_change(self.name))

    def apply_preset(self):
        preset = PRESETS[self.variables["preset"].get()]
        self.variables["start"].set(preset["start"])
        self.variables["push_out"].set(preset["push_out"])
        self.variables["strategy"].set(preset["strategy"])
        self.variables["population_size"].set(str(preset["population_size"]))

    def config(self) -> DEConfig:
        """DEConfig of the case; raises ValueError with a readable message if a field is wrong."""

        values = self.variables
        try:
            return DEConfig(
                **start_and_push_out(values["start"].get(), values["push_out"].get()),
                strategy=values["strategy"].get(),
                population_size=int(values["population_size"].get()),
                scale_factor=float(values["scale_factor"].get()),
                crossover_rate=float(values["crossover_rate"].get()),
                generations=int(values["generations"].get()),
                seed=int(values["seed"].get()),
                margin=float(values["margin"].get()),
                samples=int(values["samples"].get()),
                push_clusters=bool(values["push_clusters"].get()),
                prune=bool(values["prune"].get()),
            )
        except Exception as error:
            raise ValueError(f"Case {self.name}: {error}") from error

    def description(self) -> str:
        values = self.variables
        return (
            f"{values['start'].get()} start, push-out {values['push_out'].get()}, {values['strategy'].get()}, "
            f"NP {values['population_size'].get()}, "
            f"F {values['scale_factor'].get()}, CR {values['crossover_rate'].get()}, ε {values['margin'].get()}"
        )


class CompareApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        root.title("Path planning with DE: compare two runs")
        root.protocol("WM_DELETE_WINDOW", self.close)

        self.processes: dict[str, multiprocessing.Process] = {}
        self.queues: dict[str, multiprocessing.Queue] = {}
        self.history: dict[str, list[Progress]] = {}
        self.latest: dict[str, Progress | None] = {}
        self.summaries: dict[str, Summary] = {}
        self.descriptions: dict[str, str] = {}

        controls = ttk.Frame(root, padding=8)
        controls.grid(row=0, column=0, sticky="ns")
        ttk.Label(controls, text="Scenario").grid(row=0, column=0, sticky="w")
        self.scenario = tk.StringVar(value="scenario 3")
        scenario_box = ttk.Combobox(controls, textvariable=self.scenario, values=list(SCENARIOS), state="readonly", width=14)
        scenario_box.grid(row=0, column=1, sticky="w", pady=(0, 6))
        scenario_box.bind("<<ComboboxSelected>>", lambda _event: self.draw_scenario())

        self.running = False
        self.forms = {name: CaseForm(controls, name, self.preview) for name in CASES}
        for row, name in enumerate(CASES, start=1):
            self.forms[name].frame.grid(row=row, column=0, columnspan=2, sticky="ew", pady=4)

        buttons = ttk.Frame(controls)
        buttons.grid(row=3, column=0, columnspan=2, pady=6)
        self.run_button = ttk.Button(buttons, text="Run both", command=self.run)
        self.run_button.grid(row=0, column=0, padx=4)
        self.stop_button = ttk.Button(buttons, text="Stop", command=self.stop, state="disabled")
        self.stop_button.grid(row=0, column=1, padx=4)
        self.status = tk.StringVar(value="Choose the cases and press Run both.")
        ttk.Label(controls, textvariable=self.status, wraplength=330, foreground="#444").grid(row=4, column=0, columnspan=2, sticky="w")

        # Live plots: the two scenes and the progress of both runs
        self.figure = Figure(figsize=(11, 6.6))
        grid = self.figure.add_gridspec(2, 2, height_ratios=[3, 1.3], hspace=0.35, wspace=0.12)
        self.scene_axes = {name: self.figure.add_subplot(grid[0, column]) for column, name in enumerate(CASES)}
        self.progress_ax = self.figure.add_subplot(grid[1, :])
        self.canvas = FigureCanvasTkAgg(self.figure, master=root)
        self.canvas.get_tk_widget().grid(row=0, column=1, sticky="nsew")

        # Comparison table
        table_frame = ttk.Frame(root, padding=(8, 0, 8, 8))
        table_frame.grid(row=1, column=0, columnspan=2, sticky="nsew")
        self.table = ttk.Treeview(table_frame, columns=("metric", "A", "B", "difference"), show="headings", height=12)
        for column, title, width in (("metric", "Metric", 280), ("A", "Case A", 470), ("B", "Case B", 470), ("difference", "", 190)):
            self.table.heading(column, text=title)
            self.table.column(column, width=width, anchor="w")
        # Alternate grey rows, and a difference column whose direction toggles when its header is clicked
        self.table.tag_configure("even", background="#ffffff")
        self.table.tag_configure("odd", background="#ececec")
        self.difference_direction = "A - B"
        self.numeric_rows: dict[str, tuple[float, float, int]] = {}  # row id -> (value A, value B, digits)
        self.table.heading("difference", command=self.toggle_difference)
        self.update_difference_header()
        self.table.grid(row=0, column=0, sticky="nsew")
        table_frame.columnconfigure(0, weight=1)
        root.columnconfigure(1, weight=1)
        root.rowconfigure(0, weight=1)

        self.draw_scenario()

    # ------------------------------------------------------------ drawing
    def draw_scenario(self):
        self.boxes = Scenario.from_csv(SCENARIOS[self.scenario.get()]).as_array()
        corners = np.vstack([self.boxes[:, [0, 2]], self.boxes[:, [1, 3]], START, GOAL])
        lower, upper = corners.min(axis=0), corners.max(axis=0)
        pad = 0.05 * (upper - lower).max()
        self.curves: dict[str, LineCollection] = {}
        self.best_lines = {}
        self.texts = {}
        self.box_patches: dict[str, PatchCollection] = {}
        self.margin_patches: dict[str, PatchCollection | None] = {name: None for name in CASES}
        for name, ax in self.scene_axes.items():
            ax.clear()
            self.box_patches[name] = PatchCollection(
                [Rectangle((x1, y1), x2 - x1, y2 - y1) for x1, x2, y1, y2 in self.boxes],
                facecolors=[BOX_FACE] * len(self.boxes), edgecolors="0.45", zorder=1,
            )
            ax.add_collection(self.box_patches[name])
            self.curves[name] = LineCollection([], linewidths=0.8, zorder=3)
            ax.add_collection(self.curves[name])
            (self.best_lines[name],) = ax.plot([], [], color=CASE_COLORS[name], lw=2.4, zorder=5)
            ax.plot(*START, "o", color="C2", ms=8, zorder=6)
            ax.plot(*GOAL, "s", color="C4", ms=7, zorder=6)
            self.texts[name] = ax.text(0.01, 0.99, "", transform=ax.transAxes, va="top", fontsize=8, family="monospace",
                                       bbox=dict(boxstyle="round", facecolor="white", alpha=0.85), zorder=7)
            ax.set_xlim(lower[0] - pad, upper[0] + pad)
            ax.set_ylim(lower[1] - pad, upper[1] + pad)
            ax.set_aspect("equal")
            ax.set_title(f"Case {name}", fontsize=10, color=CASE_COLORS[name])
            ax.tick_params(labelsize=7)
        self.progress_ax.clear()
        self.progress_lines = {
            name: self.progress_ax.plot([], [], color=CASE_COLORS[name], lw=1.6, label=f"Case {name}")[0] for name in CASES
        }
        self.progress_ax.set_xlabel("function evaluations", fontsize=8)
        self.progress_ax.set_ylabel("best valid length", fontsize=8)
        self.progress_ax.tick_params(labelsize=7)
        self.progress_ax.grid(alpha=0.3)
        self.progress_ax.legend(fontsize=8, loc="upper right")
        for name in CASES:
            self.draw_margin(name)
            self.preview(name)
        self.canvas.draw_idle()

    def case_margin(self, name: str) -> float | None:
        try:
            margin = float(self.forms[name].variables["margin"].get())
        except ValueError:
            return None
        return margin if margin >= 0.0 else None

    def draw_margin(self, name: str):
        """Dashed safety margin ε of the case around every box."""

        if self.margin_patches[name] is not None:
            self.margin_patches[name].remove()
            self.margin_patches[name] = None
        margin = self.case_margin(name)
        if not margin:
            return
        self.margin_patches[name] = PatchCollection(
            [Rectangle((x1 - margin, y1 - margin), x2 - x1 + 2 * margin, y2 - y1 + 2 * margin) for x1, x2, y1, y2 in self.boxes],
            facecolors="none", edgecolors="C1", linestyles="--", linewidths=0.6, zorder=2,
        )
        self.scene_axes[name].add_collection(self.margin_patches[name])

    def preview(self, name: str):
        """Shows the design choices of a case before running: its initial curves and its clusters of boxes."""

        if self.running or not hasattr(self, "box_patches"):
            return
        self.draw_margin(name)
        values = self.forms[name].variables
        margin = self.case_margin(name) or 0.0
        start, push_out = values["start"].get(), values["push_out"].get()
        try:
            seed = int(values["seed"].get())
        except ValueError:
            seed = 0

        # A few initial curves, drawn as the run would start
        rng = np.random.default_rng(seed)
        if start == "straight line":
            starts = [np.array(STRAIGHT_LINE) + rng.normal(0.0, DEConfig().push_noise, 8) for _ in range(PREVIEW_CURVES)]
        else:
            lower, upper = init_bounds(self.boxes)
            starts = [rng.uniform(lower, upper) for _ in range(PREVIEW_CURVES)]
        t = np.linspace(0.0, 1.0, CURVE_SAMPLES)
        self.curves[name].set_segments([bezier(control_points(coords), t) for coords in starts])
        self.curves[name].set_colors([(0.35, 0.35, 0.35, 0.55)] * len(starts))
        self.best_lines[name].set_data([], [])

        # Clusters: boxes that the push-out treats as one obstacle share a color
        faces = np.tile(BOX_FACE, (len(self.boxes), 1))
        clusters_used = push_out != "none" and values["push_clusters"].get()
        if clusters_used:
            labels = box_clusters(self.boxes, margin)
            groups = [label for label in np.unique(labels) if (labels == label).sum() > 1]
            palette = matplotlib.colormaps["tab20"]
            for index, label in enumerate(groups):
                faces[labels == label] = palette(index % 20)
        self.box_patches[name].set_facecolors(faces)

        if push_out == "none":
            clusters_text = "clusters: not used (no push-out)"
        elif clusters_used:
            clusters_text = f"clusters: {len(groups)} groups of touching boxes (colored)"
        else:
            clusters_text = "clusters: off (push-out box by box)"
        self.texts[name].set_text(
            f"preview (press Run both)\n"
            f"initial curves: {start}{' + noise' if start == 'straight line' else ''}\n"
            f"{clusters_text}\n"
            f"margin ε {margin:g} {'(dashed)' if margin else '(no margin)'}\n"
            f"fast penalty: {'on' if values['prune'].get() else 'off'} (speed only)"
        )
        self.canvas.draw_idle()

    def update_plots(self):
        for name in CASES:
            progress = self.latest.get(name)
            if progress is None:
                continue
            t = np.linspace(0.0, 1.0, CURVE_SAMPLES)
            self.curves[name].set_segments([bezier(control_points(individual), t) for individual in progress.population])
            self.curves[name].set_colors([
                (0.17, 0.63, 0.17, 0.25) if penalty == 0.0 else (0.84, 0.15, 0.16, 0.18) for penalty in progress.penalties
            ])
            best = bezier(control_points(progress.population[progress.best]), t)
            self.best_lines[name].set_data(best[:, 0], best[:, 1])
            self.texts[name].set_text(
                f"generation {progress.generation}\nevaluations {progress.evaluations}\n"
                f"best length {progress.best_length:.4f}\n"
                f"{'valid' if progress.best_penalty == 0.0 else f'penalty {progress.best_penalty:.2e}'}\n"
                f"time {progress.seconds:.1f} s"
            )
            valid = [(item.evaluations, item.best_length) for item in self.history[name] if item.best_penalty == 0.0]
            if valid:
                self.progress_lines[name].set_data(*zip(*valid))
        lengths = [item.best_length for name in CASES for item in self.history.get(name, []) if item.best_penalty == 0.0]
        evaluations = [item.evaluations for name in CASES for item in self.history.get(name, [])]
        if lengths:
            low, high = min(lengths), max(lengths)
            margin = max(0.05 * (high - low), 0.01)
            self.progress_ax.set_ylim(low - margin, high + margin)
            self.progress_ax.set_xlim(0, max(evaluations) * 1.02)
        self.canvas.draw_idle()

    # ------------------------------------------------------------ runs
    def run(self):
        try:
            configs = {name: form.config() for name, form in self.forms.items()}
        except ValueError as error:
            messagebox.showerror("Invalid option", str(error))
            return

        self.draw_scenario()
        self.running = True
        for name in CASES:
            self.box_patches[name].set_facecolors([BOX_FACE] * len(self.boxes))
            self.curves[name].set_segments([])
            self.texts[name].set_text("starting...")
        self.canvas.draw_idle()
        self.table.delete(*self.table.get_children())
        self.history = {name: [] for name in CASES}
        self.latest = {name: None for name in CASES}
        self.summaries = {}
        self.descriptions = {name: form.description() for name, form in self.forms.items()}
        context = multiprocessing.get_context("spawn")
        for name, config in configs.items():
            self.queues[name] = context.Queue()
            self.processes[name] = context.Process(
                target=run_case, args=(str(SCENARIOS[self.scenario.get()]), config, self.queues[name]), daemon=True,
            )
            self.processes[name].start()
        self.run_button.configure(state="disabled")
        self.stop_button.configure(state="normal")
        self.status.set("Running both cases...")
        self.root.after(POLL_MS, self.poll)

    def poll(self):
        changed = False
        for name, queue in self.queues.items():
            while True:
                try:
                    kind, payload = queue.get_nowait()
                except queue_module.Empty:
                    break
                changed = True
                if kind == "generation":
                    self.history[name].append(payload)
                    self.latest[name] = payload
                elif kind == "done":
                    self.summaries[name] = payload
                else:
                    self.stop()
                    messagebox.showerror(f"Case {name} failed", payload)
                    return
        if changed:
            self.update_plots()
        running = [name for name in CASES if name not in self.summaries]
        if running:
            self.status.set("Running: " + ", ".join(f"case {name}" for name in running) + "...")
            self.root.after(POLL_MS, self.poll)
        else:
            self.finish()

    def finish(self):
        self.running = False
        self.run_button.configure(state="normal")
        self.stop_button.configure(state="disabled")
        self.status.set(f"Done. Paths validated with N = 10^6 and margin {VALIDATION_MARGIN}.")
        self.fill_table()

    def stop(self):
        self.running = False
        for process in self.processes.values():
            if process.is_alive():
                process.terminate()
        self.processes.clear()
        self.queues.clear()
        self.run_button.configure(state="normal")
        self.stop_button.configure(state="disabled")
        self.status.set("Stopped.")

    def close(self):
        self.stop()
        self.root.destroy()

    # ------------------------------------------------------------ table
    def update_difference_header(self):
        other = "B - A" if self.difference_direction == "A - B" else "A - B"
        self.table.heading("difference", text=f"Difference {self.difference_direction}  (click: {other})")

    def toggle_difference(self):
        self.difference_direction = "B - A" if self.difference_direction == "A - B" else "A - B"
        self.update_difference_header()
        # Rebuild the whole table in the new direction (simpler and more robust than editing the cells)
        if len(self.summaries) == 2:
            self.table.delete(*self.table.get_children())
            self.fill_table()
        self.table.update_idletasks()

    def difference(self, value_a: float, value_b: float, digits: int) -> str:
        """Signed difference in the current direction, and relative to the value subtracted."""

        first, second = (value_a, value_b) if self.difference_direction == "A - B" else (value_b, value_a)
        text = f"{first - second:+d}" if isinstance(first, int) and isinstance(second, int) else f"{first - second:+.{digits}f}"
        if second != 0:
            text += f"  ({(first - second) / abs(second):+.1%})"
        return text

    def insert_row(self, values: tuple) -> str:
        tag = "odd" if len(self.table.get_children()) % 2 else "even"
        return self.table.insert("", "end", values=values, tags=(tag,))

    def fill_table(self):
        a, b = self.summaries["A"], self.summaries["B"]
        self.numeric_rows = {}

        def fmt(value, digits=4):
            if value is None:
                return "–"
            return f"{value:.{digits}f}" if isinstance(value, float) else str(value)

        def compare(metric: str, value_a, value_b, lower_is_better: bool | None = True, digits: int = 4):
            """Row with the better value marked with a star (None values never win)."""

            cells = [fmt(value_a, digits), fmt(value_b, digits)]
            if lower_is_better is not None and value_a is not None and value_b is not None and value_a != value_b:
                better = 0 if (value_a < value_b) == lower_is_better else 1
                cells[better] += "  ★"
            numeric = value_a is not None and value_b is not None
            item = self.insert_row((metric, *cells, self.difference(value_a, value_b, digits) if numeric else ""))
            if numeric:
                self.numeric_rows[item] = (value_a, value_b, digits)

        self.insert_row(("Case", self.descriptions["A"], self.descriptions["B"], ""))
        valid = ["yes" if summary.valid else "NO" for summary in (a, b)]
        if a.valid != b.valid:
            valid[0 if a.valid else 1] += "  ★"
        self.insert_row((f"Valid (N = 10^6, margin {VALIDATION_MARGIN})", *valid, ""))
        compare("Length (validated)", a.validated_length, b.validated_length)
        compare("Penalty (validated)", a.validated_penalty, b.validated_penalty, digits=2)
        compare("Length (optimization)", a.optimized_length, b.optimized_length)
        compare("First valid generation", a.first_valid_generation, b.first_valid_generation)
        compare("Evaluations to converge (0.1%)", a.convergence_evaluations, b.convergence_evaluations)
        compare("Generations to converge (0.1%)", a.convergence_generation, b.convergence_generation)
        compare("Time to converge (s)", a.convergence_seconds, b.convergence_seconds, digits=1)
        compare("Evaluations (total)", a.evaluations, b.evaluations)
        compare("Time (total, s)", a.seconds, b.seconds, digits=1)
        self.insert_row((
            "Best control points (paste after -x)", " ".join(f"{c:.5f}" for c in a.best), " ".join(f"{c:.5f}" for c in b.best), "",
        ))


def main():
    root = tk.Tk()
    app = CompareApp(root)  # noqa: F841 (kept alive by the Tk callbacks)
    root.mainloop()


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
