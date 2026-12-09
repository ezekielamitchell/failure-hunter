"""Build the standalone notebook; use scripts/run_notebook.py for execution."""
import argparse
import hashlib
from pathlib import Path
import nbformat as nbf

ROOT = Path(__file__).resolve().parent


def build_notebook():
    cells = []
    def md(source):
        cells.append(nbf.v4.new_markdown_cell(source.strip()))
    def code(source):
        cells.append(nbf.v4.new_code_cell(source.strip()))

    md(r"""
# Failure Hunter: Finding the Scenarios That Break an Autonomous Mission

**Ezekiel A. Mitchell, ECEGR 4750 Machine Learning I, final project**

A small simulator flies a drone around a rectangle. Each flight is described by
nine numbers such as wind, battery health and radio dropout. A flight **fails** if
it strays too far from the route, runs low on battery, or takes too long.

**Question:** with the same number of test flights, does searching on purpose find
more failures than testing at random?

**How to use this notebook:** choose *Run all* first. For the demo, edit the `demo`
values in section 2, then rerun the two `DEMO` cells in section 9.

Everything here is simulated. It says nothing about a real aircraft.
""")
    core = (ROOT / "failure_hunter_core.py").read_text()
    core_hash = hashlib.sha256(core.encode()).hexdigest()
    code(r"""
# Imports and plot settings
import hashlib
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_recall_curve, precision_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

get_ipython().run_line_magic("matplotlib", "inline")
INK, ACCENT = "#161616", "#ff3a0d"
DARK_GREY, GREY, LIGHT_GREY = "#6f6e69", "#8a8984", "#a9a8a2"
plt.rcParams.update({"font.size": 11, "figure.dpi": 110, "axes.titlesize": 12,
                     "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": "#161616",
                     "xtick.color": "#2b2b2b", "ytick.color": "#2b2b2b",
                     "axes.spines.top": False, "axes.spines.right": False,
                     "legend.frameon": False, "savefig.transparent": False, "savefig.facecolor": "white"})
FIG_DIR, RES_DIR = Path("figures"), Path("results")
FIG_DIR.mkdir(exist_ok=True)
RES_DIR.mkdir(exist_ok=True)
RUN_START = time.perf_counter()
RUN_STARTED_UTC = datetime.now(timezone.utc).isoformat()

# Everything the notebook reports is collected here and saved by the last cell.
results = {"schema_version": 2}   # numbers  -> results/metrics.json
archive, plot_data = {}, {}       # raw arrays and curve data


def keep_arrays(prefix, sim_output, **extra):
    # Store simulator outputs so the saved results can be checked later.
    archive.update({prefix + name: value for name, value in extra.items()})
    for key in ARRAY_KEYS:
        archive[prefix + key] = sim_output[key]
""" + f"\nCORE_SOURCE_SHA256 = {core_hash!r}\n")
    md(r"""
## 1. The simulator and the three rules

The route is a 400 m by 300 m rectangle flown at 12 m/s. Before the third side the
drone needs a go-ahead over the radio. If the radio is down, it waits, and waiting
costs time and battery.

A flight fails if it breaks any of these rules:

- it gets more than **50 m** from the route,
- it finishes with less than **15%** battery,
- it takes longer than **230 s**.

The **margin** is how far the flight is from its closest rule. Below zero means it
failed.

The next cell is the full simulator and search code. You do not need to read it to
follow the rest.
""")
    code(core)
    code(r"""
# Show the nine scenario parameters
results["config"] = experiment_config()
for name, low, high in PARAMS:
    print(f"{name:18s} {low:6g} to {high:g}")
""")
    md(r"""
## 2. Two example flights

`nominal` is a calm day. `demo` is a rough one. **Edit `demo` for the live demo.**
""")
    code(r"""
# Two example scenarios and a plotting helper
nominal = dict(wind_speed=0., wind_dir=0., gust_amp=0., gps_noise=0., compass_bias=0.,
               dropout_start=0., dropout_duration=0., payload=0., battery_health=1.)
demo = dict(wind_speed=7.8, wind_dir=100., gust_amp=3.5, gps_noise=3., compass_bias=-10.,
            dropout_start=50., dropout_duration=30., payload=.7, battery_health=.92)

def scenario_vector(values):
    return np.array([values[name] for name in NAMES], dtype=float)

def show_mission(x, title, ax=None, purpose="visualization"):
    # Fly one scenario and draw its path.
    r = simulate(x, record=True, purpose=purpose)
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 4.8))
    path = r["path"][0]
    last = min(int(round(r["time"][0] / DT)) + 1, len(path))
    flags = [name for name, flag in zip(MODES, r["violations"][0]) if flag]
    verdict = "FAIL: " + ", ".join(flags) if flags else "PASS"
    heading = f"{title}: {verdict}"
    if len(heading) > 65:
        heading = f"{title}\n{verdict}"
    ax.plot(WAYPOINTS[:, 0], WAYPOINTS[:, 1], "--", color=DARK_GREY, label="planned route", lw=1.1)
    ax.plot(path[:last, 0], path[:last, 1], color=ACCENT if flags else INK,
            label="flown path", lw=2)
    ax.scatter(*WAYPOINTS[APPROVAL_LEG], marker="s", color=INK, s=65,
               label="approval gate", zorder=5)
    ax.set(title=f"{heading}\nmargin {r['margin'][0]:.2f}; max route distance {r['max_xte'][0]:.1f} m\n"
                 f"reserve {100*r['reserve'][0]:.1f}%; time {r['time'][0]:.1f} s; hold {r['hold_time'][0]:.1f} s",
           xlabel="x (m)", ylabel="y (m)")
    ax.set_aspect("equal", adjustable="datalim")
    ax.legend(loc="best", fontsize=9)
    return r
""")
    code(r"""
# Fly both examples and plot them
fig, axes = plt.subplots(1, 2, figsize=(11, 5))
nominal_result = show_mission(scenario_vector(nominal), "Nominal", axes[0])
demo_result = show_mission(scenario_vector(demo), "Shared demo", axes[1])
fig.tight_layout()
fig.savefig(FIG_DIR / "mission_examples.png", dpi=180)
plt.show()
results["examples"] = {"nominal": single_outcome(scenario_vector(nominal), nominal_result),
                       "demo": single_outcome(scenario_vector(demo), demo_result)}
""")
    md(r"""
## 3. Build the dataset

Fly 20,000 random scenarios and label each one pass or fail. Then split them:
60% to train the models, 20% to choose between models, and 20% held back for the
final test.
""")
    code(r"""
# Simulate 20,000 scenarios, then split
N_DATA = 20000
X_raw = random_scenarios(N_DATA, np.random.default_rng(SEED))
sim = simulate(X_raw, purpose="offline_dataset")
y = sim["fail"].astype(int)
X_all = features(X_raw)   # wind direction becomes sine and cosine: ten model inputs
train_idx, temporary_idx = train_test_split(np.arange(N_DATA), test_size=.4, stratify=y, random_state=SEED)
valid_idx, test_idx = train_test_split(temporary_idx, test_size=.5, stratify=y[temporary_idx], random_state=SEED)
X_train, X_valid, X_test = X_all[train_idx], X_all[valid_idx], X_all[test_idx]
y_train, y_valid, y_test = y[train_idx], y[valid_idx], y[test_idx]
assert len(set(train_idx) | set(valid_idx) | set(test_idx)) == N_DATA   # no scenario is in two splits

results["dataset"] = dict(scenarios=N_DATA, failures=int(y.sum()), failure_rate=float(y.mean()),
    train=len(train_idx), valid=len(valid_idx), test=len(test_idx), features=FEATURE_NAMES,
    split_failures={"train": int(y_train.sum()), "valid": int(y_valid.sum()), "test": int(y_test.sum())},
    by_requirement={name: int(sim["violations"][:, j].sum()) for j, name in enumerate(MODES)},
    by_dominant_requirement={name: int((sim["mode"] == j).sum()) for j, name in enumerate(MODES)},
    violation_signatures=violation_summary(sim["violations"]),
    multi_requirement_failures=int((sim["violations"].sum(axis=1) > 1).sum()))
keep_arrays("dataset_", sim, X=X_raw, y=y)
archive.update(train_indices=train_idx, valid_indices=valid_idx, test_indices=test_idx)

print(f"{y.sum():,} of {N_DATA:,} scenarios fail ({100 * y.mean():.1f}%)")
print(f"Split: {len(train_idx):,} train / {len(valid_idx):,} validation / {len(test_idx):,} test")
print("Failures by rule (one flight can break several):", results["dataset"]["by_requirement"])
""")
    code(r"""
# Map where the failures occur
fig, axes = plt.subplots(1, 2, figsize=(11, 4.1))
colors = [ACCENT, INK, DARK_GREY]
for ax, column, ylabel in zip(axes, [1, 6], ["wind direction (degrees)", "link dropout duration (s)"]):
    ax.scatter(X_raw[~y.astype(bool), 0], X_raw[~y.astype(bool), column], color="#dddcd6", s=3, label="pass", rasterized=True)
    for j, name in enumerate(MODES):
        keep = sim["mode"] == j
        ax.scatter(X_raw[keep, 0], X_raw[keep, column], color=colors[j], s=9, label="dominant: " + name)
    ax.set(xlabel="wind speed (m/s)", ylabel=ylabel)
axes[0].legend(fontsize=8, loc="upper left")
fig.suptitle(f"{N_DATA:,} uniform scenarios; {int(y.sum()):,} failures ({100*y.mean():.2f}%)\nColor shows dominant margin, not all violated requirements", fontsize=12)
fig.tight_layout()
fig.savefig(FIG_DIR / "failure_map.png", dpi=180)
plt.show()
""")
    md(r"""
## 4. Train two models to predict failure

**Logistic regression** is the simple baseline. The **neural network** is tried in
twelve versions (three sizes, two penalty strengths, two learning rates). The
version with the best **average precision** on the validation set is kept.

Accuracy is not used because 95% of flights pass, so always guessing "pass" would
look good and find nothing.
""")
    code(r"""
# Scoring helper and logistic regression baseline
def score(y_true, probability):
    predicted = probability >= results["config"]["model"]["decision_threshold"]
    return dict(precision=float(precision_score(y_true, predicted, zero_division=0)),
                recall=float(recall_score(y_true, predicted, zero_division=0)),
                f1=float(f1_score(y_true, predicted, zero_division=0)),
                roc_auc=float(roc_auc_score(y_true, probability)),
                average_precision=float(average_precision_score(y_true, probability)))

logistic = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=SEED))
logistic.fit(X_train, y_train)
logistic_valid = score(y_valid, logistic.predict_proba(X_valid)[:, 1])
results["models"] = {"logistic_regression": {"valid": logistic_valid}}
print(f"Logistic regression, validation average precision: {logistic_valid['average_precision']:.3f}")
""")
    code(r"""
# Try twelve neural networks, keep the best
mlp_search, best_mlp, best_row = [], None, None
for hidden in [(32,), (64, 64), (128, 64, 32)]:
    for alpha in [1e-4, 1e-2]:
        for rate in [1e-3, 1e-2]:
            model = make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=hidden,
                alpha=alpha, learning_rate_init=rate, activation="relu", solver="adam", max_iter=300,
                early_stopping=True, validation_fraction=.1, n_iter_no_change=15, random_state=SEED))
            model.fit(X_train, y_train)
            row = dict(hidden=list(hidden), alpha=alpha, learning_rate=rate,
                       epochs=int(model[-1].n_iter_), **score(y_valid, model.predict_proba(X_valid)[:, 1]))
            mlp_search.append(row)
            print(f"layers={str(hidden):15s} penalty={alpha:<7g} rate={rate:<6g} "
                  f"validation average precision={row['average_precision']:.3f}")
            if best_row is None or row["average_precision"] > best_row["average_precision"]:
                best_mlp, best_row = model, row
results["models"].update(mlp_search=mlp_search, mlp_selected=best_row,
                         selection_metric="validation average_precision", decision_threshold=.5)
print(f"\nKept: layers={tuple(best_row['hidden'])}, penalty={best_row['alpha']}, rate={best_row['learning_rate']}")
""")
    md(r"""
## 5. Final test

Both models are scored once on the 4,000 flights they have never seen.
""")
    code(r"""
# Final test scores and plots
test_probability_logistic = logistic.predict_proba(X_test)[:, 1]
test_probability_mlp = best_mlp.predict_proba(X_test)[:, 1]
logistic_test = score(y_test, test_probability_logistic)
mlp_test = score(y_test, test_probability_mlp)
cm = confusion_matrix(y_test, test_probability_mlp >= .5, labels=[0, 1])
results["models"]["logistic_regression"]["test"] = logistic_test
results["models"].update(mlp_test=mlp_test, mlp_confusion_matrix=cm.tolist(), test_reporting_passes=1,
                         test_positive_count=int(y_test.sum()), test_negative_count=int((y_test == 0).sum()))
archive.update(test_y=y_test, test_probability_logistic=test_probability_logistic,
               test_probability_mlp=test_probability_mlp)
for name, row in [("Logistic regression", logistic_test), ("Neural network", mlp_test)]:
    print(f"{name:20s} precision {row['precision']:.3f}  recall {row['recall']:.3f}  "
          f"F1 {row['f1']:.3f}  average precision {row['average_precision']:.3f}")
print(f"Neural network: caught {cm[1, 1]} of {cm[1].sum()} real failures, with {cm[0, 1]} false alarms")

fig, axes = plt.subplots(1, 2, figsize=(11, 4.1), gridspec_kw={"width_ratios": [1.15, 1]})
plot_data["precision_recall"] = {}
for name, probability, color in [("Logistic regression", test_probability_logistic, LIGHT_GREY),
                                  ("Neural network", test_probability_mlp, INK)]:
    precision, recall, _ = precision_recall_curve(y_test, probability)
    axes[0].plot(recall, precision, label=name, color=color, lw=1.7)
    plot_data["precision_recall"][name] = {"recall": recall.tolist(), "precision": precision.tolist()}
axes[0].axhline(y_test.mean(), color=GREY, ls=":", label="test failure prevalence")
axes[0].set(xlabel="recall", ylabel="precision", title="Held-out precision-recall curves")
axes[0].legend(fontsize=9)
axes[1].imshow(cm, cmap=matplotlib.colors.LinearSegmentedColormap.from_list("moss", ["#f3f2ee", INK]))
for row in range(2):
    for col in range(2):
        axes[1].text(col, row, str(cm[row, col]), ha="center", va="center", fontsize=15,
                     color="#f3f2ee" if cm[row, col] > cm.max()/2 else INK)
axes[1].set(xticks=[0, 1], yticks=[0, 1], xticklabels=["predicted pass", "predicted fail"],
            yticklabels=["actual pass", "actual fail"], title="Neural network, threshold 0.5")
fig.tight_layout()
fig.savefig(FIG_DIR / "model_results.png", dpi=180)
plt.show()
""")
    md(r"""
## 6. Hunt for failures

Three hunters each get exactly **1,000 simulated flights** per run, and each runs
five times with different random seeds:

- **Random search** tries 1,000 random scenarios.
- **GA on the simulator** is a genetic algorithm. It keeps the scenarios closest
  to failing, mixes them, changes them a little, and repeats.
- **GA on the neural network** lets the network pick its 1,000 most likely
  failures, then checks them in the simulator.

Two things are counted: **how many** different failing scenarios were found, and
**how varied** they are (spread and outcome bins). Many failures can still be near
copies of each other.
""")
    code(r"""
# Run the three hunters, five seeds each
HUNTERS = {"Random search": hunt_random, "GA on the simulator": hunt_ga_sim,
           "GA on the neural network": lambda seed: hunt_ga_model(seed, best_mlp)}
METHOD_SLUGS = {"Random search": "random", "GA on the simulator": "ga_sim", "GA on the neural network": "ga_model"}
N_RUNS, RUN_SEEDS = 5, list(range(1, 6))
hunt = {}
results["hunt"] = {"budget": BUDGET, "runs": N_RUNS, "seeds": RUN_SEEDS}
plot_data["hunt_curves"] = {}
for name, hunter in HUNTERS.items():
    runs, summaries = [], []
    for seed in RUN_SEEDS:
        bits, X, r = hunter(seed)
        summary, curve, keep = summarize_run(seed, bits, X, r)
        assert summary["simulator_evaluations"] == BUDGET
        summaries.append(summary)
        runs.append({"seed": seed, "bits": bits, "X_all": X, "result": r, "keep": keep,
                     "curve": curve, "X": X[keep], "summary": summary})
        keep_arrays(f"{METHOD_SLUGS[name]}_seed{seed}_", r, bits=bits.astype(np.uint8), X=X,
                    curve=curve, fitness=r.get("fitness", r["margin"]))
    hunt[name] = runs
    results["hunt"][name] = summarize_method(summaries)
    plot_data["hunt_curves"][name] = [run["curve"].tolist() for run in runs]

print(f"Failures found per {BUDGET:,} simulated flights (mean of {N_RUNS} runs):\n")
for name in HUNTERS:
    r = results["hunt"][name]
    print(f"{name:26s} {r['mean']:7.1f} ± {r['std']:4.1f}   spread {r['spread']:.3f}   "
          f"outcome bins {r['behavior_bins']['base']['mean']:.1f}")
""")
    md(r"""
## 7. Try other genetic algorithm settings

Nine settings: three population sizes and three mutation strengths, five runs
each. This is for comparison only. The main result in section 6 uses the setting
chosen beforehand (population 50, 20 generations, mutation scale 1).
""")
    code(r"""
# Try nine genetic algorithm settings
GA_GRID, MUT_SCALES = [(20, 50), (50, 20), (100, 10)], [.5, 1., 3.]
ga_search = []
for n_pop, n_gen in GA_GRID:
    for mut in MUT_SCALES:
        reused = (n_pop, n_gen, mut) == (50, 20, 1.)   # already run in section 6
        summaries = []
        for seed in RUN_SEEDS:
            if reused:
                summary = hunt["GA on the simulator"][seed - 1]["summary"]
            else:
                bits, X, r = hunt_ga_sim(seed, n_pop, n_gen, mut, purpose="ga_grid_additional")
                summary, curve, keep = summarize_run(seed, bits, X, r)
                keep_arrays(f"grid_p{n_pop}_g{n_gen}_m{str(mut).replace('.', 'p')}_seed{seed}_", r,
                            bits=bits.astype(np.uint8), X=X)
            summaries.append(summary)
        found = [row["found"] for row in summaries]
        row = dict(population=n_pop, generations=n_gen, mutation_scale=mut,
                   found_per_run=found, mean=float(np.mean(found)), std=float(np.std(found)),
                   spread=float(np.mean([s["spread"] for s in summaries])),
                   simulator_evaluations_per_run=[s["simulator_evaluations"] for s in summaries],
                   surrogate_evaluations_per_run=[s["surrogate_evaluations"] for s in summaries],
                   reused_main_runs=reused)
        ga_search.append(row)
        print(f"population {n_pop:3d}, generations {n_gen:2d}, mutation scale {mut:.1f}: "
              f"{row['mean']:6.1f} ± {row['std']:4.1f} failures" + ("   (main setting)" if reused else ""))
results["ga_search"] = ga_search
""")
    code(r"""
# Plot the hunt results
fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.3))
hunter_colors = {"Random search": LIGHT_GREY, "GA on the simulator": INK, "GA on the neural network": ACCENT}
for name, runs in hunt.items():
    for j, run in enumerate(runs):
        axes[0].plot(np.arange(1, BUDGET + 1), run["curve"], color=hunter_colors[name],
                     alpha=.75, lw=1.3, label=name if j == 0 else None)
axes[0].set(xlabel="simulator evaluations (duplicates consume budget)",
            ylabel="exact-distinct confirmed failing inputs", title="Online confirmation yield: five seeds per method")
axes[0].legend(fontsize=8)
axes[1].scatter(X_raw[:, 0], X_raw[:, 6], s=3, color="#e6e5e0")
axes[1].scatter(X_raw[y.astype(bool), 0], X_raw[y.astype(bool), 6], s=8, color="#b9b8b2", alpha=.6,
                label="failures in uniform dataset")
for name in ["GA on the simulator", "GA on the neural network"]:
    found = hunt[name][0]["X"]
    axes[1].scatter(found[:, 0], found[:, 6], s=13, color=hunter_colors[name], alpha=.65,
                    label=name + " (seed 1)")
axes[1].set(xlabel="wind speed (m/s)", ylabel="link dropout duration (s)",
            title="A two-parameter projection of discovered inputs")
axes[1].legend(fontsize=7.5, loc="upper left")
fig.tight_layout()
fig.savefig(FIG_DIR / "hunt_results.png", dpi=180)
plt.show()

ratio = results["hunt"]["GA on the simulator"]["mean"] / results["hunt"]["Random search"]["mean"]
print(f"The genetic algorithm found {ratio:.1f} times as many failing scenarios as random search.")
""")
    md(r"""
## 8. The worst flight the hunt found

The lowest margin among the 5,000 flights in the five main genetic algorithm runs.
It is the worst one found, not the worst one possible.
""")
    code(r"""
# Find and replay the lowest-margin scenario
worst_run = min(hunt["GA on the simulator"], key=lambda row: float(row["result"]["margin"].min()))
worst_index = int(np.argmin(worst_run["result"]["margin"]))
worst = worst_run["X_all"][worst_index]
worst_summary = single_outcome(worst_run["X_all"], worst_run["result"], worst_index)
worst_summary.update(seed=worst_run["seed"], evaluation_index=worst_index,
                     predicted_failure_probability=float(best_mlp.predict_proba(features(worst))[0, 1]))
results["worst_scenario"] = worst_summary
print(f"Margin {worst_summary['margin']:.3f}; rules broken: {', '.join(worst_summary['violated_requirements'])}")
fig, ax = plt.subplots(figsize=(6.2, 5.1))
replay = show_mission(worst, f"Lowest margin, main direct-GA runs (seed {worst_run['seed']})", ax)
for key in ARRAY_KEYS:   # the replay must match what the hunt recorded
    np.testing.assert_allclose(replay[key][0], worst_run["result"][key][worst_index], rtol=0, atol=1e-12)
fig.tight_layout()
fig.savefig(FIG_DIR / "worst_scenario.png", dpi=180)
plt.show()
""")
    md(r"""
## 9. Live demo

**DEMO 1** asks the neural network how likely the `demo` scenario from section 2 is
to fail, then flies it to see what really happens.

**DEMO 2** runs a fresh hunt (a new seed) against random search.
""")
    code(r"""
# DEMO 1: predict, then fly one scenario
demo_x = scenario_vector(demo)
demo_probability = float(best_mlp.predict_proba(features(demo_x))[0, 1])
print(f"Neural network's predicted chance of failure: {100 * demo_probability:.1f}%")
fig, ax = plt.subplots(figsize=(6.2, 5.1))
live_result = show_mission(demo_x, "Shared live demo", ax, purpose="live_scenario_demo")
fig.tight_layout()
plt.show()
results["live_demo"] = {"scenario": single_outcome(demo_x, live_result),
                         "predicted_failure_probability": demo_probability}
print("Rules broken in the simulator:", {name: bool(flag) for name, flag in zip(MODES, live_result["violations"][0])})
""")
    code(r"""
# DEMO 2: fresh hunt versus random search
demo_seed = 2026
live_hunters = {}
for name, fn in [("Random search", hunt_random), ("GA on the simulator", hunt_ga_sim)]:
    bits, X, r = fn(demo_seed, purpose="live_search_demo")
    summary, curve, keep = summarize_run(demo_seed, bits, X, r)
    live_hunters[name] = summary
    print(f"{name:20s} found {summary['found']:4d} failing scenarios in "
          f"{summary['simulator_evaluations']:,} simulated flights")
results["live_demo"].update(seed=demo_seed, hunters=live_hunters)
""")
    md(r"""
## 10. What it means

- Searching on purpose finds far more failures than random testing with the same
  number of flights.
- Many of those failures are near copies, so the count overstates the variety.
- The neural network is the better predictor, but hunting with it alone keeps
  finding almost the same failure.
- This is a toy simulator with one route and five search seeds. It does not show
  anything about a real aircraft.

**Learning outcome:** building a labeled dataset from a simulator, keeping model
selection separate from the final test, comparing a linear model with a neural
network on rare events, writing a genetic algorithm, and counting results fairly.

**AI assistance:** AI tool (Perplexity Deep Research) was used for research and technical review under the author's direction. The author is responsible for the content.

**References:**

- A. Géron, *Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow*,
  3rd ed., O'Reilly, 2022.
- J. Brownlee, "Simple Genetic Algorithm From Scratch in Python," Machine
  Learning Mastery, 2021 (course example, with the two-point crossover from
  Homework 3).
- F. Pedregosa et al., "Scikit-learn: Machine Learning in Python," *Journal of
  Machine Learning Research* 12, pp. 2825–2830, 2011.
- Scikit-learn documentation: [MLPClassifier](https://scikit-learn.org/stable/modules/generated/sklearn.neural_network.MLPClassifier.html),
  [average_precision_score](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html).
- Project code: <https://github.com/ezekielamitchell/failure-hunter>.

The last cell is bookkeeping. It checks the simulation counts and saves the
results files. It is not part of the demo.
""")
    code(r"""
# Check the simulation counts, save results
phase_ledger = {phase: dict(counts) for phase, counts in sorted(SIMULATION_LEDGER.items())}
expected_counts = {"offline_dataset": 20000, "main_random": 5000, "main_ga_sim": 5000,
                   "main_ga_model": 5000, "ga_grid_additional": 40000,
                   "visualization": 3, "live_scenario_demo": 1, "live_search_demo": 2000}
assert {name: row["scenario_evaluations"] for name, row in phase_ledger.items()} == expected_counts
assert all(v == BUDGET for name in HUNTERS for v in results["hunt"][name]["simulator_evaluations_per_run"])
assert all(v == BUDGET for row in ga_search for v in row["simulator_evaluations_per_run"])
assert sum(results["dataset"]["by_dominant_requirement"].values()) == int(y.sum())
assert sum(results["dataset"]["violation_signatures"].values()) == int(y.sum())
results["accounting"] = dict(
    phases=phase_ledger,
    total_simulator_evaluations=sum(row["scenario_evaluations"] for row in phase_ledger.values()),
    main_comparison_simulator_evaluations=15000,
    main_comparison_surrogate_evaluations=30000,
    offline_dataset_simulator_evaluations=N_DATA,
    offline_fits={"logistic_regression": 1, "mlp_candidates": len(mlp_search),
                  "training_partition_rows": len(train_idx), "mlp_internal_validation_fraction": .1},
    additional_grid_simulator_evaluations=40000, reused_grid_baseline_runs=5,
    visualization_simulator_evaluations=3, live_demo_simulator_evaluations=2001,
    model_queries_outside_search={"validation_candidate_rows": 13 * len(valid_idx),
                                  "test_reporting_rows": 2 * len(test_idx),
                                  "worst_and_live_demo_rows": 2},
    note="Scenario counts, not Python batch-call counts; offline costs excluded only from the stated online comparison.")
results["verification"] = dict(all_hunter_budgets_exact=True, train_valid_test_disjoint=True,
    test_reporting_passes=1, dominant_counts_sum_to_failures=True,
    independent_requirement_counts_may_overlap=True,
    worst_scope="all five main direct-GA runs; 5000 cached evaluations",
    worst_replay_matches_cached_output=True, core_sha256=CORE_SOURCE_SHA256)

np.savez_compressed(RES_DIR / "run_data.npz", **archive)
(RES_DIR / "plot_data.json").write_text(json.dumps(plot_data, indent=2) + "\n")
(RES_DIR / "metrics.json").write_text(json.dumps(results, indent=2, sort_keys=True) + "\n")
total_seconds = time.perf_counter() - RUN_START
receipt = dict(started_utc=RUN_STARTED_UTC,
    environment={"python": sys.version.split()[0], "numpy": np.__version__, "scikit_learn": sklearn.__version__,
                 "matplotlib": matplotlib.__version__, "platform": platform.system(), "machine": platform.machine()},
    timings={"total_notebook_seconds": total_seconds}, core_sha256=CORE_SOURCE_SHA256,
    result_sha256={path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                   for path in [RES_DIR / "metrics.json", RES_DIR / "run_data.npz", RES_DIR / "plot_data.json"]})
(RES_DIR / "run_receipt.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
print(f"Every hunter run used exactly {BUDGET:,} simulated flights.")
print(f"Total simulated flights in this notebook: {results['accounting']['total_simulator_evaluations']:,}")
print(f"Saved results/metrics.json and the other results files. Runtime: {total_seconds:.0f} s")
""")
    notebook = nbf.v4.new_notebook(cells=cells, metadata={
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
        "failure_hunter": {"schema_version": 2, "core_sha256": core_hash,
            "code_sha256": hashlib.sha256("\n".join(c.source for c in cells if c.cell_type == "code").encode()).hexdigest()},
    })
    return notebook


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", nargs="?", default=str(ROOT / "failure_hunter.ipynb"))
    args = parser.parse_args()
    notebook = build_notebook()
    nbf.write(notebook, args.output)
    print(f"Built {len(notebook.cells)} cells; execute with python scripts/run_notebook.py")


if __name__ == "__main__":
    main()
