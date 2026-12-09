# Failure Hunter: presentation and demo guide

This guide matches the corrected experiment in results/metrics.json. It is a rehearsal aid; read the delivered notebook and practice the demo before presenting. The project is a synthetic demonstration of classification-assisted failure search.

## The central claim

“On this simulator, the direct genetic algorithm found an average of 735.2 exact-distinct failing inputs in 1,000 simulations, compared with 48.8 for random search, 15.07 times the yield. The searches concentrate in parts of the scenario space, so this is a failure-yield result, not proof of broader safety coverage.”

Follow with: “The neural-guided search had mean yield 1000.0 and mean within-run input spread 0.009. I report outcome-bin diversity alongside those counts to make its concentration visible.”

Avoid saying “15 times the coverage,” “every new bitstring is a new failure mode,” “the model guarantees safety,” or “the neural search is fastest.” Use the new ratio above; the old 985-failure dataset and its trained models describe the earlier implementation.

## A 13-minute rehearsal plan

The deck contains the main talk and hidden backup material. Use the slide notes for page-specific wording. This topic plan is a target rather than a measured rehearsal time.

| Topic | Time | What the audience should understand |
|---|---:|---|
| Title and problem | 0:45 | Search can find concentrated failures that uniform testing encounters rarely |
| Mission, requirements and data | 1:30 | One route, nine inputs, deterministic simulator, independent failure flags |
| Approach, methods and model selection | 1:45 | Training/validation/test roles; logistic baseline and MLP grid |
| Metrics and search setup | 1:30 | AP versus recall; actual 1,000-simulation budget and offline costs |
| Key classifier and hunt results | 2:00 | Higher yield and concentration can happen together |
| Lowest-margin scenario and limitations | 1:00 | Show every violated requirement; lowest margin among five main direct-GA runs |
| Live notebook demonstration | 2:30 | Change one scenario, compare prediction to simulation, run a budgeted hunt |
| Lessons, conclusion and links | 1:00 | What was learned and what the experiment does not establish |
| **Total** | **13:00** | Leaves two minutes below the 15-minute upper limit |

## Demo sequence

1. Open the executed notebook. Run it top to bottom before class in the environment you intend to use. Check that the final cells exist and the saved results agree with the paper and deck.
2. Start at the final live-demo section with the shared demo dictionary. Explain one parameter change in advance, such as increasing dropout duration or changing wind. Do not promise that a small edit must cause failure; threshold behavior can be nonlinear.
3. Run the scenario cell. Read the model's predicted probability and the simulator's pass/fail result separately. Show maximum route distance, final reserve, elapsed time, hold time, and every violated requirement. A large predicted probability is a model score, not a physical guarantee.
4. Point to the flown trajectory and the approval location. If it waits, explain that the simulator latches the wait while disconnected and assumes immediate approval after reconnection. It does not model a person's response or an actual command protocol.
5. Run the final hunt comparison. Read its measured simulation count and its failing-input count. Explain that this demonstration seed is separate from the five seeds in the paper and need not reproduce their mean.
6. If execution is delayed, use the saved outputs to explain the completed run and identify them as saved outputs. Do not claim a failed live run succeeded. Keep the delivered PDF/PowerPoint and executed notebook available offline. The default shared scenario has prediction 0.979, geofence and energy violations, 57.94 m maximum distance, 11.88% reserve, 201.0 s duration and 10.5 s hold. The saved hunt demo at seed 2026 finds 59 random versus 724 direct-GA exact-distinct failing inputs.

Individual demo reruns add evaluations to the session ledger. Restart and Run all before regenerating the official metrics; do not rerun the final export cell after ad hoc demonstration calls and expect the original phase counts.

The notebook is an interactive code-and-plot demonstration, not a real-time flight animation. Spend the live time explaining one cause-and-effect change rather than rerunning every training configuration on stage.

## Ten difficult questions and accurate answers

### 1. Did every method really get the same 1,000-simulation budget?

Yes for the online comparison: the simulator counts evaluated scenario rows, and each run records exactly 1,000. A vectorized call can contain many rows, so function-call count is different from simulation count. Direct GA reuses its original simulator outputs for summaries rather than simulating the archive again. Neural search also makes 6,000 model evaluations per run and uses a model learned from a separate 20,000-simulation dataset. This is equal online simulator cost, not equal total computational cost or wall-clock time.

### 2. Are these really distinct failures, or slight variations of the same case?

They are exact-distinct failing inputs within each run. That definition removes identical bitstrings but does not identify distinct mechanisms. I therefore report mean within-run input spread, independent violation signatures and outcome-bin counts at three resolutions. At the base resolution, random/direct-GA/neural-GA means are 36.8, 142.0 and 1.8 occupied bins. Even these are coarse behavioral summaries, not ground-truth root causes.

### 3. Why can neural-guided search find many failures when test recall is only 0.531?

Recall at threshold 0.5 asks how many failures are detected in the uniformly sampled held-out test distribution. Search instead selects inputs with the largest predicted failure probabilities and concentrates there. It can have high precision in a small region while missing failures elsewhere. The test confusion matrix has 92 false negatives and 104 true positives, so the network is not a complete failure detector. High search yield does not establish coverage or calibration.

### 4. Was the test set used to pick the model or threshold?

No in the corrected implementation. The 12,000/4,000/4,000 stratified split is fixed; preprocessing is fit on training data. The 12 MLP settings are chosen using external-validation average precision. The 0.5 threshold is fixed. After selection, the final test prediction vectors are reused for all tables and plots. Internal MLP early stopping separately holds out 10% of the training partition and monitors accuracy. This describes the code's selection/reporting separation, not an unverifiable claim that no earlier project iteration ever inspected test results.

### 5. Why use average precision instead of accuracy, and is AP the same as PR AUC?

Only 4.905% of the dataset fails, so predicting pass everywhere would achieve 95.095% accuracy while finding no failures. Average precision evaluates failure ranking across thresholds. scikit-learn computes a non-interpolated recall-weighted average of precision, not trapezoidal PR area. The selected network's test AP is 0.788, compared with 0.641 for logistic regression. Precision and recall at 0.5 remain useful because ranking quality alone does not determine an operating threshold.

### 6. What does the fitness margin mean, and why can a case have several failure labels?

The fitness is the minimum of normalized geofence, energy-reserve and time margins. A negative value means at least one requirement is violated; more negative means worse under that chosen normalization. Every requirement has its own Boolean flag, and binary failure is their OR. A dominant label is merely the most negative normalized margin. Dataset counts overlap: 123 scenarios violate multiple requirements. Changing normalization could change the GA's priorities even when the binary labels stay unchanged.

### 7. Why a neural network, and have you proved the GA itself adds value to neural ranking?

Logistic regression is an interpretable baseline with a linear decision boundary in the engineered features. The MLP can represent nonlinear interactions. Wind direction is encoded as sine and cosine, giving ten classifier features from nine scenario parameters. The held-out metrics compare the two selected models for this split. However, the neural-guided experiment does not isolate the GA's contribution from learned ranking. A fair next ablation would score 6,000 random candidate inputs with the same network and simulate the top 1,000, then compare yield and diversity over additional seeds.

### 8. Is the hold-for-approval behavior actually human oversight?

It is a limited model of a communication-dependent gate. Once the vehicle reaches the gate during a dropout, it stays in a persistent waiting state; GPS-estimate jitter cannot resume the leg. Time and energy accumulate while it waits. The model assumes approval is immediate when the link is available and freezes position during the hold. It does not represent a real operator, authentication, denial, response delay, or station-keeping dynamics. It must not be presented as a validated human-authorization mechanism.

### 9. Does finding these failures say anything about a real autonomous vehicle?

Only about the method's behavior on this toy model. The simulator uses a point-like vehicle, a rectangular route, hand-chosen parameter ranges and thresholds, and one fixed noise sequence. It continues simulation even if the energy requirement is violated. The worst observed case has modeled reserve -31.6%, meaning energy demand exceeded the available budget; it is not physically negative charge. The subsequent trajectory is a diagnostic model extrapolation. It lacks real aerodynamics, perception, terrain, multiple missions and physical validation. A deterministic label is reproducible for this implementation; it is not evidence of operational safety or a certification result.

### 10. What would you change first, and what did the corrections teach you?

First add the equal-candidate-pool neural-ranking baseline and a prespecified diversity-aware objective, then evaluate on new seeds, routes and noise realizations. The corrections taught me to count actual simulator work, separate an active controller leg from the whole-route geofence, latch stateful behavior, keep overlapping requirements, and choose worst-case examples from the entire declared set of runs. The paper's GA sweep is exploratory; its best setting needs confirmation on unseen seeds. The largest gain is a more defensible experiment, not preserving a flattering old number.

## Answers that should stay explicit

- A near-100% neural search yield does not imply near-100% test recall or calibrated probabilities.
- A 50 m corridor includes its boundary. Geofence distance is checked at sampled 0.5 s positions; continuous-time excursions between samples are not separately certified.
- Exact input uniqueness is computed within runs. Pooled requirement counts sum those run summaries; they are not globally deduplicated across five runs.
- The direction component of input spread is linear and can be inflated around 0°/360°. The classifier itself uses sine/cosine encoding.
- A positive margin does not mean every physically relevant safety requirement has been tested.
- Passing tests are useful for estimating prevalence and learning boundaries. Random search is a baseline, not “wasted” computation.
- AI tool (Perplexity Deep Research) was used for research and technical review under the author's direction. The author is responsible for the content.

## Submission and access check

The supplied final-demo instructions list December 9, 2026 at 4:00 PM Pacific as the submission deadline. Verify the live course page if the instructor changed it; a presentation scheduled the next day does not by itself change the listed submission time. The detailed rubric PDF was not supplied in the reviewed materials.

Before submission, push the final revision to the repository, confirm the Colab link opens the pushed notebook, and submit the GitHub link on Canvas.
