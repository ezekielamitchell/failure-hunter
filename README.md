# Failure Hunter

## Finding the Scenarios That Break an Autonomous Mission

Final project for ECEGR 4750 Machine Learning I, Seattle University, Fall 2026. Author: Ezekiel A. Mitchell.

This project studies **failure discovery in a synthetic simulator**. A classifier predicts which input scenarios will fail; a genetic algorithm searches for failing inputs. The comparison measures failure yield under a fixed number of simulator evaluations. It does not establish a wall-clock speed advantage or the safety of a real vehicle.

## What it does

1. Simulate a 1,400 m rectangular mission under wind, sensor error, one communication dropout, payload and battery wear.
2. Label 20,000 random scenarios against a route corridor, final energy reserve and completion deadline. The simulator labels **981 / 20,000 = 4.905%** as failures.
3. Fit logistic regression and select a scikit-learn MLPClassifier using an external validation set.
4. Compare random search, direct simulator-guided GA and neural-network-guided GA across five seeds. Each online run actually evaluates **1,000 scenarios in the simulator**.

## Results

| Hunter | Unique failing inputs per run, mean ± SD | Mean within-run input spread | Occupied outcome bins, mean |
|---|---:|---:|---:|
| Random search | 48.8 ± 6.1 | 0.266 | 36.8 |
| GA on the simulator | 735.2 ± 26.5 | 0.182 | 142.0 |
| GA on the neural network | 1000.0 ± 0.0 | 0.009 | 1.8 |

All means are over seeds 1–5. SD uses ddof=0. Unique means exact equality of the nine decoded input values within one run; it does not mean a new failure mechanism. Direct GA finds **15.07 times** as many exact-distinct failing inputs as random search in this experiment. The spread and outcome-bin columns describe concentration; the yield ratio is not a ratio of scenario-space coverage.

Input spread is the mean of nine normalized marginal standard deviations, first computed within each run, then averaged across runs. Wind direction is treated linearly in this legacy descriptive statistic, so wraparound at 0°/360° is a limitation. Outcome bins combine the three violation flags with maximum route distance, final reserve, completion time and accumulated approval hold, using widths 10 m / 0.05 / 10 s / 5 s. Half- and double-width sensitivity results are in results/metrics.json. Occupied bins are a stricter descriptive measure than bit-level distinctness, but are not identified root causes.

| Classifier, held-out test set | Precision | Recall | F1 | ROC AUC | Average precision |
|---|---:|---:|---:|---:|---:|
| Logistic regression | 0.769 | 0.408 | 0.533 | 0.958 | 0.641 |
| Neural network | 0.832 | 0.531 | 0.648 | 0.984 | 0.788 |

The stratified split contains 12,000 training, 4,000 validation and 4,000 test scenarios. Scaling uses training data only. The 12 MLP settings are selected by external-validation average precision. MLP internal early stopping holds out 10% of the training partition and monitors accuracy. The classification threshold is fixed at 0.5. Test predictions are produced in the final reporting stage and reused for the plots and metrics; the test set does not choose the model or threshold.

Average precision uses scikit-learn's non-interpolated definition; it is not trapezoidal precision–recall area. At 0.5, recall is 0.531 for the selected network, so good ranking does not mean it catches every failure.

![Failure yield and where the hunts concentrate](figures/hunt_results.png)

## Simulator contract and accounting

The true position is checked at each 0.5 s step against the **union of the finite route segments**. Distance at or below 50 m passes. The minimum of normalized geofence, reserve and time margins supplies the direct-GA fitness. Failure is the OR of the independent requirement flags, with final reserve below 15% or elapsed time above 230 s also failing. A displayed dominant requirement is only the minimum-margin category; it does not suppress other violations.

Independent dataset violation counts are energy: 558, geofence: 529, time: 20. These overlap: 123 scenarios violate more than one requirement. Do not add those counts to infer the number of failed missions.

Once the vehicle reaches the approval point during a dropout, its waiting state persists until the link is available. Position-estimate jitter cannot resume a route leg. The toy model assumes approval is immediate when communication is available; it does not implement an actual human authorization system. Time and energy continue during the hold. Energy depletion does not terminate this diagnostic simulation: a negative modeled reserve represents energy demand beyond the available budget, not a physically negative battery charge. Later trajectory and time values in such a case are model extrapolations.

The per-run 1,000-evaluation budget counts scenario simulations, not Python batch calls. First-pass simulator outputs are cached for summaries and diversity calculations. Neural guidance also uses 6,000 model evaluations per run and benefits from the separate 20,000-simulation labeled dataset. Those offline and model costs are reported separately; they are not free. Plot replays and live demonstrations have their own ledger entries. The nine-setting GA sweep is exploratory, not a confirmed improvement on unseen seeds.

## Open and run

[Open the notebook in Google Colab](https://colab.research.google.com/github/ezekielamitchell/failure-hunter/blob/main/failure_hunter.ipynb). The notebook is self-contained and its saved outputs are included. In Colab, choose Runtime, then Run all.

For the presentation, run the notebook once before class. Use the final live-demo cells to change the shared demo dictionary, compare the model prediction with the simulated outcome and trajectory, then run the budgeted hunt demonstration. The notebook prints and plots results; it is not a real-time animation.

Locally, use Python 3.11 and the pinned environment where practical:

    python -m pip install -r requirements.txt
    python scripts/run_notebook.py

The runner starts a fresh kernel, executes every cell and saves the executed notebook; results/run_receipt.json records the environment and elapsed time. To inspect interactively, open failure_hunter.ipynb in Jupyter and choose Run All.

To rebuild the notebook source after a code change and then execute it:

    python build_fh_notebook.py
    python scripts/run_notebook.py

The notebook embeds failure_hunter_core.py so a single uploaded notebook can run without a local module. After regenerating the source, execute it again before distributing it; do not replace the saved executed copy with an unexecuted template.

To rebuild the paper from final metrics:

    python build_fh_paper.py

To rebuild the slides:

    python tools/build_slides.py

Rebuild documents only after the notebook has produced its final metrics and figures.

## Project files

| Path | Purpose |
|---|---|
| failure_hunter.ipynb | Standalone executed notebook, complete experiment and live demo |
| failure_hunter_core.py | Simulator and search implementation embedded by the notebook builder |
| results/metrics.json | Deterministic numerical source for reports and figures |
| results/run_data.npz | Dataset, splits, held-out predictions and cached main-search inputs/outcomes |
| results/run_receipt.json | Environment, timestamps, elapsed time and provenance |
| results/plot_data.json | Curve data behind the precision-recall and hunt plots |
| results/artifact_validation.json | Output of scripts/validate_results.py |
| figures/ | Regenerated figures |
| paper/ | Report PDF and its Markdown source text |
| slides/ | Editable PowerPoint with speaker notes |
| PRESENTATION_GUIDE.md | Rehearsal plan, demo sequence and ten difficult questions with answers |
| tests/ | Focused simulator, accounting and aggregation regression checks |
| scripts/ | Notebook runner and results validator |
| build_fh_notebook.py, build_fh_paper.py, tools/build_slides.py | Build scripts for the notebook, paper and slides |

Public repository: [ezekielamitchell/failure-hunter](https://github.com/ezekielamitchell/failure-hunter).

## Scope, limitations and next experiments

This is a two-dimensional toy model, one route, hand-chosen requirements and parameter ranges, and one fixed noise realization. No real vehicle, mission or operational data is used. Labels are deterministic outcomes of this implementation, not ground truth about real aircraft safety. Failures can occur at low wind because energy and waiting time also matter. The study has five search seeds, a prespecified direct-GA baseline and an exploratory GA sweep; it does not identify independent physical failure mechanisms or certify coverage.

Useful follow-up work is a comparison of the simulator with logged flights of a small quadcopter such as the DJI Neo 2, an equally sized neural-ranked random candidate pool, diversity-aware search, additional routes and noise realizations, calibrated thresholds, and a larger prespecified evaluation across seeds. The present results do not isolate the benefit of the GA operator from the benefit of a learned ranking function.

## Learning outcome and contribution

The project connects supervised classification with optimization-based testing. Skills include vectorized simulation, deterministic experiment design, stratified splitting, training-only preprocessing, validation-based model selection, evolutionary search, regression testing, and explaining failure yield separately from diversity. Tools include Python, NumPy, scikit-learn, Matplotlib and Jupyter; the dataset is generated by the mission simulator. Ezekiel A. Mitchell is the sole student author.

## References and assistance

- A. Géron, Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow, 3rd ed., O'Reilly, 2022.
- J. Brownlee, “Simple Genetic Algorithm From Scratch in Python,” Machine Learning Mastery, 2021.
- F. Pedregosa et al., “Scikit-learn: Machine Learning in Python,” JMLR 12, 2825–2830, 2011.
- [scikit-learn MLPClassifier documentation](https://scikit-learn.org/stable/modules/generated/sklearn.neural_network.MLPClassifier.html).
- [scikit-learn average_precision_score documentation](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html).
- AI tool (Perplexity Deep Research) was used for research and technical review under the author's direction. The author is responsible for the content.
