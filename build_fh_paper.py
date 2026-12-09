"""Build the Failure Hunter paper from the saved, revised experiment.

Usage (from any working directory):
    python /path/to/failure-hunter/build_fh_paper.py

Requires reportlab and Pillow. Run the notebook first to create
results/metrics.json and figures/*.png. No network or private helper is used.
The PDF and an editable Markdown companion are written under paper/ by default.
Edit the prose in this generator to rebuild both artifacts together.
"""

from __future__ import annotations

import argparse
import html
import json
import math
import re
from pathlib import Path

from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.platypus import (
    Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer,
    Table, TableStyle,
)

ROOT = Path(__file__).resolve().parent
TITLE = "Failure Hunter: Finding the Scenarios That Break an Autonomous Mission"
AUTHOR = "Ezekiel A. Mitchell"
PDF_NAME = "Mitchell-Ezekiel-Final-Project-Failure-Hunter.pdf"
REPO_URL = "https://github.com/ezekielamitchell/failure-hunter"
INK = colors.HexColor("#17212b")
MUTED = colors.HexColor("#4e5966")
ACCENT = colors.HexColor("#244d6b")
PALE = colors.HexColor("#eef3f6")
RULE = colors.HexColor("#b6c3cc")


def clean(text):
    return " ".join(text.split())


def plain(text):
    text = re.sub(r"<b>(.*?)</b>", r"**\1**", text, flags=re.S)
    text = re.sub(r"<i>(.*?)</i>", r"*\1*", text, flags=re.S)
    text = re.sub(r"<super>(.*?)</super>", r"^\1", text, flags=re.S)
    text = re.sub(r"<sub>(.*?)</sub>", r"_\1", text, flags=re.S)
    text = re.sub(r"<br\s*/?>", " ", text)
    text = re.sub(r"<[^>]+>", "", text)
    return html.unescape(text)


def counts_text(counts):
    return " / ".join(f"{counts[key]:,}" for key in ("geofence", "energy", "time"))


class Paper:
    """One content source for the PDF and editable Markdown companion."""

    def __init__(self, root, destination):
        self.root = root
        self.destination = destination
        self.width = letter[0] - 2 * 46
        self.story = []
        self.markdown = []
        base = getSampleStyleSheet()
        self.styles = {
            "body": ParagraphStyle(
                "Body", parent=base["BodyText"], fontName="Times-Roman",
                fontSize=10.4, leading=13.2, textColor=INK,
                spaceAfter=6.4, alignment=TA_LEFT,
            ),
            "title": ParagraphStyle(
                "PaperTitle", fontName="Times-Bold", fontSize=17, leading=19.5,
                textColor=INK, alignment=TA_CENTER, spaceAfter=11,
            ),
            "byline": ParagraphStyle(
                "Byline", fontName="Times-Roman", fontSize=10.3, leading=13,
                alignment=TA_CENTER, textColor=MUTED, spaceAfter=1,
            ),
            "heading": ParagraphStyle(
                "Heading", fontName="Times-Bold", fontSize=12, leading=14,
                textColor=INK, spaceBefore=7, spaceAfter=6, keepWithNext=True,
            ),
            "subhead": ParagraphStyle(
                "Subhead", fontName="Times-Bold", fontSize=10.4, leading=13,
                textColor=INK, spaceBefore=4, spaceAfter=4, keepWithNext=True,
            ),
            "caption": ParagraphStyle(
                "Caption", fontName="Times-Italic", fontSize=8.9, leading=11.2,
                textColor=MUTED, spaceAfter=6.5,
            ),
            "table": ParagraphStyle(
                "TableBody", fontName="Times-Roman", fontSize=9.1, leading=11,
                textColor=INK, spaceAfter=0,
            ),
            "tablehead": ParagraphStyle(
                "TableHead", fontName="Times-Bold", fontSize=8.9, leading=10.5,
                textColor=INK, spaceAfter=0,
            ),
            "reference": ParagraphStyle(
                "Reference", fontName="Times-Roman", fontSize=9, leading=11.2,
                textColor=INK, spaceAfter=5, wordWrap="LTR",
            ),
            "equation": ParagraphStyle(
                "Equation", fontName="Times-Italic", fontSize=10.5, leading=14,
                textColor=INK, alignment=TA_CENTER, spaceBefore=2, spaceAfter=7,
            ),
        }

    def title(self):
        self.story.append(Paragraph(TITLE, self.styles["title"]))
        for line in (
            AUTHOR, "ECEGR 4750 01 - Machine Learning I",
            "Dr. Swetha Varadarajan | December 9, 2026",
        ):
            self.story.append(Paragraph(line, self.styles["byline"]))
        self.story.append(Spacer(1, 10))
        self.markdown += [
            f"# {TITLE}", "", AUTHOR, "", "ECEGR 4750 01 - Machine Learning I",
            "Dr. Swetha Varadarajan | December 9, 2026", "",
        ]

    def heading(self, text, level=2):
        key = "heading" if level == 2 else "subhead"
        self.story.append(Paragraph(text, self.styles[key]))
        self.markdown += [f"{'#' * level} {plain(text)}", ""]

    def paragraph(self, text, style="body"):
        text = clean(text)
        self.story.append(Paragraph(text, self.styles[style]))
        self.markdown += [plain(text), ""]

    def table(self, caption, rows, widths, left=(0,), padding=4.3):
        assert abs(sum(widths) - self.width) < 0.1
        cell_rows = []
        for i, row in enumerate(rows):
            key = "tablehead" if i == 0 else "table"
            out = []
            for j, value in enumerate(row):
                style = ParagraphStyle(
                    f"{key}_{i}_{j}", parent=self.styles[key],
                    alignment=TA_LEFT if j in left else TA_CENTER,
                )
                out.append(Paragraph(str(value), style))
            cell_rows.append(out)
        table = Table(cell_rows, colWidths=widths, repeatRows=1, hAlign="LEFT")
        table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), PALE),
            ("LINEABOVE", (0, 0), (-1, 0), 0.65, ACCENT),
            ("LINEBELOW", (0, 0), (-1, 0), 0.5, RULE),
            ("LINEBELOW", (0, -1), (-1, -1), 0.55, RULE),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("LEFTPADDING", (0, 0), (-1, -1), 6),
            ("RIGHTPADDING", (0, 0), (-1, -1), 6),
            ("TOPPADDING", (0, 0), (-1, -1), padding),
            ("BOTTOMPADDING", (0, 0), (-1, -1), padding),
        ]))
        self.story.append(KeepTogether([
            Paragraph(clean(caption), self.styles["caption"]), table, Spacer(1, 8),
        ]))
        self.markdown += [f"*{plain(clean(caption))}*", ""]
        for i, row in enumerate(rows):
            self.markdown.append("| " + " | ".join(plain(str(x)).replace("|", r"\|") for x in row) + " |")
            if i == 0:
                self.markdown.append("| " + " | ".join("---" for _ in row) + " |")
        self.markdown.append("")

    def figure(self, name, caption, max_height=190, width=None):
        path = self.root / "figures" / name
        if not path.is_file():
            raise FileNotFoundError(f"Run the notebook first; missing figure: {path}")
        with PILImage.open(path) as image:
            iw, ih = image.size
        draw_width = min(width or self.width, self.width)
        draw_height = draw_width * ih / iw
        if draw_height > max_height:
            draw_width *= max_height / draw_height
            draw_height = max_height
        figure = Image(str(path), width=draw_width, height=draw_height)
        figure.hAlign = "CENTER"
        self.story.append(KeepTogether([
            figure, Spacer(1, 4), Paragraph(clean(caption), self.styles["caption"]),
        ]))
        self.markdown += [f"![{plain(clean(caption))}](../figures/{name})", ""]

    def page(self):
        self.story.append(PageBreak())
        self.markdown += ["<!-- page break -->", ""]

    @staticmethod
    def footer(canvas, doc):
        canvas.saveState()
        canvas.setStrokeColor(RULE)
        canvas.setLineWidth(0.4)
        canvas.line(46, 34, letter[0] - 46, 34)
        canvas.setFillColor(MUTED)
        canvas.setFont("Times-Roman", 8)
        canvas.drawString(46, 23, "Failure Hunter | ECEGR 4750 | Ezekiel A. Mitchell")
        canvas.drawRightString(letter[0] - 46, 23, str(doc.page))
        canvas.restoreState()

    def build(self):
        self.destination.parent.mkdir(parents=True, exist_ok=True)
        doc = SimpleDocTemplate(
            str(self.destination), pagesize=letter,
            leftMargin=46, rightMargin=46, topMargin=38, bottomMargin=46,
            title=TITLE, author=AUTHOR,
            subject="Final project: synthetic mission failure prediction and search",
            creator="Failure Hunter portable ReportLab paper generator", pageCompression=1,
        )
        doc.build(self.story, onFirstPage=self.footer, onLaterPages=self.footer)
        source = self.destination.with_suffix(".md")
        source.write_text(
            "<!-- Generated by build_fh_paper.py from results/metrics.json. "
            "Edit that generator to rebuild PDF and Markdown together. -->\n\n"
            + "\n".join(self.markdown), encoding="utf-8"
        )
        print(f"Built {self.destination}")
        print(f"Editable content: {source}")


def paper_configuration(metrics):
    """Map the recorded method configuration to prose values."""
    cfg = metrics["config"]
    simulator, model, ga = cfg["simulator"], cfg["model"], cfg["ga"]
    internal_count = math.ceil(model["validation_fraction"] * metrics["dataset"]["train"])
    route = simulator["route"]
    return {
        "seed": cfg["seed"],
        "parameters": [(row["name"], row["low"], row["high"]) for row in cfg["parameters"]],
        "route_length": sum(math.dist(a, b) for a, b in zip(route[:-1], route[1:])),
        "airspeed": simulator["airspeed"],
        "lookahead": simulator["lookahead"],
        "dt": simulator["dt"],
        "horizon": simulator["horizon"],
        "endurance": simulator["endurance"],
        "geofence": simulator["geofence"],
        "reserve": simulator["reserve"],
        "time_limit": simulator["time_limit"],
        "arrival_tolerance": simulator["waypoint_arrival_tolerance"],
        "payload_power": simulator["payload_power_coefficient"],
        "max_epochs": model["max_iter"],
        "logistic_max_iter": model["logistic_max_iter"],
        "validation_fraction": model["validation_fraction"],
        "patience": model["n_iter_no_change"],
        "early_stop_count": internal_count,
        "weight_training_count": metrics["dataset"]["train"] - internal_count,
        "threshold": model["decision_threshold"],
        "bits": ga["bits_per_parameter"],
        "tournament_size": ga["tournament_size"],
        "crossover": ga["crossover_probability"],
        "direct_population": ga["direct_population"],
        "direct_generations": ga["direct_generations"],
        "direct_mutation": ga["baseline_mutation_scale"],
    }


def write_paper(metrics, root, output):
    """Compose the paper. Experiment values are read from saved metrics."""
    m = metrics
    if m.get("schema_version", 0) < 2:
        raise ValueError("This paper requires revised schema-version-2 metrics.")
    v = paper_configuration(m)
    d, models, h = m["dataset"], m["models"], m["hunt"]
    lr = models["logistic_regression"]["test"]
    nn = models["mlp_test"]
    sel, cm = models["mlp_selected"], models["mlp_confusion_matrix"]
    names = ("Random search", "GA on the simulator", "GA on the neural network")
    rs, gs, gn = (h[name] for name in names)
    budget, runs = h["budget"], h["runs"]
    ratio = gs["mean"] / rs["mean"]
    bin_ratio = gs["behavior_bins"]["base"]["mean"] / rs["behavior_bins"]["base"]["mean"]
    bin_orders = [sorted(names, key=lambda name: h[name]["behavior_bins"][scale]["mean"], reverse=True)
                  for scale in ("half", "base", "double")]
    bin_order_sentence = (
        "The mean ordering is unchanged at all three tested widths."
        if all(order == bin_orders[0] for order in bin_orders)
        else "The mean ordering changes with the tested widths."
    )
    best_ga = max(m["ga_search"], key=lambda row: row["mean"])
    worst = m["worst_scenario"]
    reserve_note = " (energy-budget deficit)" if worst["reserve"] < 0 else ""
    test_failures = cm[1][0] + cm[1][1]
    test_passes = cm[0][0] + cm[0][1]
    neural_candidates = sorted(set(gn["surrogate_evaluations_per_run"]))
    assert len(neural_candidates) == 1
    neural_candidates = neural_candidates[0]
    for name in names:
        assert h[name]["simulator_evaluations_per_run"] == [budget] * runs
    assert test_failures + test_passes == d["test"]
    assert sum(cm[1]) == d["split_failures"]["test"]
    assert models["test_reporting_passes"] == 1
    p = Paper(root, output)

    # Page 1: question and precisely defined simulator.
    p.title()
    p.heading("Abstract")
    p.paragraph(f"""
        This project studies failure prediction and search in a deterministic, two-dimensional
        mission simulator. Each scenario varies {len(v['parameters'])} environmental, sensor,
        communication and vehicle parameters. The simulator checks a route corridor, final energy
        reserve and completion time. Of {d['scenarios']:,} uniformly sampled scenarios,
        {d['failures']:,} fail ({100 * d['failure_rate']:.3f} percent).
        A multilayer perceptron (MLP) achieves test average precision {nn['average_precision']:.3f},
        compared with {lr['average_precision']:.3f} for logistic regression. Across {runs} seeds,
        a genetic algorithm (GA) using simulator margin finds {gs['mean']:.1f} unique failing inputs
        per {budget:,} additional simulator evaluations, compared with {rs['mean']:.1f} for random
        search ({ratio:.2f} times as many). The neural-network-guided GA finds {gn['mean']:.1f},
        with mean within-run spread {gn['spread']:.3f}. These counts measure distinct inputs,
        not independent failure mechanisms. Overlapping violations and behavioral bins qualify
        the search comparison. All data and findings concern this toy simulator.
    """)
    p.heading("1. Introduction")
    p.paragraph("""
        A mission can satisfy its requirements in ordinary conditions and still fail in a
        narrow combination of wind, sensor error, communication loss and battery condition.
        This project asks whether learned predictions and evolutionary search can find such
        inputs more often than uniform random testing. Passing random tests remain useful:
        they characterize the sampled operating region and provide negative training examples.
        The goal here is specifically failure discovery under a limited additional simulation budget.
    """)
    p.paragraph(f"""
        <b>Objectives and scope.</b> First, predict binary mission failure from scenario
        parameters without simulating that input. Second, compare three hunters using an equal,
        measured budget of {budget:,} scenario evaluations per run. The experiment records both
        yield and diversity. It is a course exercise in classification, optimization and
        evaluation; it does not validate a real vehicle or establish operational safety.
    """)
    p.heading("2. Methodology")
    p.paragraph(f"""
        <b>Dynamics and route.</b> A point vehicle follows a {v['route_length']:,.0f} m rectangular
        route at {v['airspeed']:g} m/s commanded airspeed with a {v['lookahead']:g} m lookahead.
        Integration uses {v['dt']:g} s steps and a {v['horizon']:g} s horizon. Wind and gusts change
        ground velocity; compass bias rotates the command; filtered noisy position controls
        waypoint progression. A leg completes when estimated along-track progress reaches
        within {v['arrival_tolerance']:g} m of its endpoint. The controller tracks the active leg. The geofence evaluator
        independently measures the nearest distance to the union of all finite route segments,
        with projections clamped to segment endpoints, at every sampled position.
    """)
    p.paragraph(f"""
        <b>Approval gate and resource accounting.</b> Before the third leg, the simulator assumes
        immediate operator approval when communication is available. During an outage at the
        gate, a persistent waiting state holds position until the link returns; sensor noise
        cannot clear that state. Holding still consumes time and energy. The model does not
        simulate a human response, denial or response delay. Power is constant for a scenario:
        (1 + {v['payload_power']:g} &times; payload) / ({v['endurance']:g} &times; battery health)
        of modeled usable battery per second, starting from a reserve of one.
    """)
    p.paragraph(f"""
        <b>Requirements and margin.</b> A pass requires maximum route deviation
        d &le; {v['geofence']:g} m, final reserve b &ge; {100 * v['reserve']:g} percent, and
        completion time t &le; {v['time_limit']:g} s. Each violation is retained independently.
        The scalar search margin is the minimum of the three normalized margins:
    """)
    p.paragraph(
        f"m = min[({v['geofence']:g} - d) / {v['geofence']:g}, "
        f"(b - {v['reserve']:g}) / {1-v['reserve']:g}, "
        f"({v['time_limit']:g} - t) / {v['time_limit']:g}].",
        style="equation",
    )
    p.paragraph("""
        A negative margin means at least one requirement is violated. A nonfinishing mission
        receives the horizon time and therefore fails the time requirement. The minimum-margin
        requirement is only a dominant label for plotting; it does not replace the other flags.
        The normalization sets search tradeoffs and is not calibrated physical risk.
    """)

    # Page 2: documented inputs, example traces and reproducible split.
    p.page()
    p.heading("2.1 Scenario space and labeled dataset")
    meaning = {
        "wind_speed": ("m/s", "Steady wind speed"),
        "wind_dir": ("degrees", "Direction toward which wind blows"),
        "gust_amp": ("m/s", "Amplitude of a slow sinusoidal gust"),
        "gps_noise": ("m", "Position-noise standard deviation"),
        "compass_bias": ("degrees", "Constant heading error"),
        "dropout_start": ("s", "Communication outage start"),
        "dropout_duration": ("s", "Communication outage duration"),
        "payload": ("", f"Load term; up to {100 * v['payload_power']:g}% extra power"),
        "battery_health": ("", "Usable battery fraction"),
    }
    rows = [["Parameter", "Uniform range", "Interpretation"]]
    for name, low, high in v["parameters"]:
        unit, explanation = meaning[name]
        rows.append([name, f"{low:g} to {high:g} {unit}".strip(), explanation])
    p.table("Table 1. Independently sampled scenario parameters.", rows,
            [130, 124, p.width - 254], left=(0, 1, 2))
    p.paragraph(f"""
        The dataset uses seed {v['seed']} and contains {d['scenarios']:,} continuous uniform
        draws from Table 1. The simulator labels {d['failures']:,} as failures
        ({100 * d['failure_rate']:.3f} percent). Independent violation counts are
        {d['by_requirement']['geofence']:,} geofence, {d['by_requirement']['energy']:,} energy
        and {d['by_requirement']['time']:,} time; {d['multi_requirement_failures']:,}
        scenarios violate more than one requirement. These counts overlap and must not be
        added to recover the total number of failed scenarios.
    """)
    p.figure(
        "mission_examples.png",
        "Figure 1. Nominal and illustrative stressed missions. "
        "The route corridor is evaluated against the complete finite path. All violated "
        "requirements are reported in each verdict.",
        max_height=240,
    )
    p.paragraph(f"""
        <b>Data separation.</b> Stratified splitting assigns {d['train']:,} scenarios to training,
        {d['valid']:,} to external validation and {d['test']:,} to test. Their failure counts are
        {d['split_failures']['train']:,}, {d['split_failures']['valid']:,} and
        {d['split_failures']['test']:,}, respectively. Wind direction is replaced by its sine and
        cosine, producing {len(d['features'])} features. Each classifier uses a StandardScaler
        pipeline fitted only to the outer training partition. Neither the external validation
        partition nor the test partition is used to fit the scaler or model weights.
    """)
    p.paragraph("""
        The simulator reuses one fixed Gaussian noise sequence, scaled by each scenario's
        noise parameter, so identical inputs have identical outcomes. This improves repeatability
        but does not measure failure probability over fresh noise realizations. Labels are
        evaluations of the specified model, not ground truth about a physical aircraft.
    """)

    # Page 3: classification model, selection and held-out results.
    p.page()
    p.heading("2.2 Classifiers and model selection")
    hidden_grid = sorted({tuple(row["hidden"]) for row in models["mlp_search"]})
    alpha_grid = sorted({row["alpha"] for row in models["mlp_search"]})
    learning_grid = sorted({row["learning_rate"] for row in models["mlp_search"]})
    p.paragraph(f"""
        Logistic regression supplies a linear baseline with maximum iteration count
        {v['logistic_max_iter']}. The MLP uses ReLU activations and
        Adam [1, 3]. The {len(models['mlp_search'])}-setting grid combines hidden layers
        {', '.join(str(x) for x in hidden_grid)}, L2 penalties
        {' or '.join(f'{x:g}' for x in alpha_grid)}, and initial learning rates
        {' or '.join(f'{x:g}' for x in learning_grid)}.
        Training allows up to {v['max_epochs']} epochs with random state {v['seed']}.
        Early stopping reserves {100 * v['validation_fraction']:g} percent of the outer
        training data and monitors <i>accuracy</i>, with patience {v['patience']} [4].
        Thus {v['weight_training_count']:,} examples update MLP weights and
        {v['early_stop_count']:,} support internal stopping; the external validation set
        remains separate.
    """)
    p.paragraph(f"""
        The final setting maximizes external-validation average precision (AP).
        AP weights precision by successive recall increments; it is not trapezoidal
        precision-recall area [5]. Precision, recall, F1 and ROC AUC are also reported.
        An always-pass rule would score {100 * (1 - d['failure_rate']):.2f} percent
        accuracy on the full dataset, which makes accuracy alone misleading.
        The decision threshold stays at {v['threshold']:g}.
        The test set is held out from model and threshold selection and evaluated in one
        final reporting pass in this revised run; saved predictions are reused for its plots.
    """)
    p.heading("3. Results")
    p.table(
        f"Table 2. Held-out test results: {d['test']:,} scenarios, {test_failures:,} failures. "
        f"Threshold-dependent metrics use {v['threshold']:g}.",
        [["Model", "Precision", "Recall", "F1", "ROC AUC", "AP"]] + [
            [label] + [f"{row[key]:.3f}" for key in
                       ("precision", "recall", "f1", "roc_auc", "average_precision")]
            for label, row in (("Logistic regression", lr), ("Neural network", nn))
        ],
        [142, 76, 70, 66, 80, p.width - 434],
    )
    p.paragraph(f"""
        The selected MLP has hidden layers {tuple(sel['hidden'])}, L2 penalty
        {sel['alpha']:g}, initial learning rate {sel['learning_rate']:g}, and
        {sel['epochs']} completed epochs. Its external-validation AP is
        {sel['average_precision']:.3f}. At the fixed threshold it detects
        {cm[1][1]} of {test_failures} test failures, misses {cm[1][0]}, and produces
        {cm[0][1]} false alarms among {test_passes:,} passing missions.
        The nonlinear model has higher observed test AP and recall in this run.
        No feature ablation establishes which interactions cause the difference.
    """)
    p.figure(
        "model_results.png",
        "Figure 2. Test precision-recall curves and the selected MLP's confusion matrix. "
        "The dotted line is test failure prevalence, not a classifier threshold.",
        max_height=224,
    )
    p.heading("3.1 Search design")
    p.paragraph(f"""
        Each hunter is repeated for seeds {', '.join(str(x) for x in h['seeds'])}.
        Search inputs share a {v['bits']}-bit-per-parameter grid, giving
        {v['bits'] * len(v['parameters'])}-bit chromosomes. Random search samples that
        grid uniformly; decoding divides by {2 ** v['bits']:,}, so upper bounds are excluded.
        The GA follows the course reference's selection and mutation structure [2], with
        tournaments of size {v['tournament_size']},
        two-point crossover with probability {v['crossover']:g}, and bit mutation
        probability equal to the mutation scale divided by chromosome length.
        There is no elitism or explicit pressure for novelty.
    """)

    # Page 4: measured costs and main yield comparison.
    p.page()
    p.heading("3.2 Search budgets and failure yield")
    p.paragraph(f"""
        The prespecified simulator GA minimizes the continuous margin with population
        {v['direct_population']} for {v['direct_generations']} evaluated generations and
        mutation scale {v['direct_mutation']:g}. Its objective evaluations are cached
        for reporting, so results are not simulated a second time.
        The neural GA maximizes predicted failure probability, evaluates
        {neural_candidates:,} model candidates, and sends its {budget:,}
        highest-scoring exact-distinct inputs to the simulator for confirmation.
        Model scores are not simulator-confirmed labels.
    """)
    p.table(
        f"Table 3. Measured per-run online work; all {runs} runs satisfy these counts.",
        [["Hunter", "Simulator scenario evaluations", "Model candidate evaluations"]] + [
            [name, str(h[name]["simulator_evaluations_per_run"][0]),
             str(h[name]["surrogate_evaluations_per_run"][0])]
            for name in names
        ],
        [214, 153, p.width - 367],
    )
    p.paragraph(f"""
        The comparison equalizes <i>additional simulator evaluations</i>, not total
        computation. The offline dataset already costs {d['scenarios']:,} simulations;
        training and model selection add computation. The neural hunter uses that
        fitted model, whereas the other hunters do not. Repeated evaluated inputs still
        consume budget. Visualization replays and the interactive demo are recorded
        separately from the benchmark. No wall-clock speed or amortization claim follows.
    """)
    p.table(
        f"Table 4. Unique failing inputs per {budget:,} evaluations over {runs} seeds. "
        "SD is the population standard deviation across those runs. "
        "Spread is the mean of within-run normalized marginal standard deviations.",
        [["Hunter", "Mean yield", "SD", "Spread", "Geofence / energy / time"]] + [
            [name, f"{h[name]['mean']:.1f}", f"{h[name]['std']:.1f}",
             f"{h[name]['spread']:.3f}", counts_text(h[name]["by_requirement"])]
            for name in names
        ],
        [157, 69, 47, 55, p.width - 328],
    )
    p.paragraph(f"""
        The simulator GA yields {ratio:.2f} times as many unique failing inputs as
        random search in this experiment. This is a gain in input yield, not a
        {ratio:.2f}-fold increase in distinct bugs or verified coverage.
        The last column sums independent violations after exact deduplication
        within each run; a scenario may contribute to multiple columns, and runs are
        not deduplicated against one another.
    """)
    p.figure(
        "hunt_results.png",
        "Figure 3. Search yield as actual simulator budget is consumed, and a projection "
        "of discovered inputs. Concentrated inputs can have distinct bitstrings; the "
        "projection alone does not establish distinct mechanisms or complete coverage.",
        max_height=218,
    )
    p.paragraph(f"""
        The neural hunter's mean input spread is {gn['spread']:.3f}, versus
        {gs['spread']:.3f} for the simulator GA and {rs['spread']:.3f} for random search.
        Spread averages parameter-wise standard deviations after range normalization.
        It is a within-run descriptor, not pooled spread or a coverage metric, and
        treating direction linearly introduces a discontinuity at the angle boundary.
    """)

    # Page 5: stricter descriptive diversity and exploratory GA sweep.
    p.page()
    p.heading("3.3 Behavioral diversity and sensitivity")
    widths = rs["behavior_bins"]["base"]["widths"]
    p.paragraph(f"""
        Exact input uniqueness prevents duplicate counting, but nearby parameters may
        produce similar behavior. Two supplemental measures use cached outputs:
        represented violation signatures and occupied behavioral bins. A signature
        contains the three independent flags. A bin combines it with floor(outcome / width)
        for maximum route deviation, final reserve, completion time and accumulated
        approval hold. Base widths are {widths[0]:g} m, {widths[1]:g} reserve fraction,
        {widths[2]:g} s and {widths[3]:g} s, with zero origins.
        Identical half/base/double widths apply to every hunter as a sensitivity check;
        neither measure identifies root causes.
    """)
    p.table(
        f"Table 5. Mean represented signatures and occupied failing-outcome bins per run "
        f"across {runs} seeds. Smaller widths resolve finer distinctions.",
        [["Hunter", "Signatures", "Half widths", "Base widths", "Double widths"]] + [
            [name, f"{sum(h[name]['signatures_per_run']) / runs:.1f}"] +
            [f"{h[name]['behavior_bins'][scale]['mean']:.1f}" for scale in ("half", "base", "double")]
            for name in names
        ],
        [172, 77, 90, 90, p.width - 429],
    )
    p.heading("3.4 GA settings and lowest-margin example")
    p.table(
        f"Table 6. Exploratory simulator-GA sweep: {budget:,} evaluations per run, "
        f"{runs} seeds per setting. The main setting reuses the same measured runs.",
        [["Population", "Generations", "Mutation scale", "Mean yield", "SD", "Spread"]] + [
            [str(row["population"]), str(row["generations"]), f"{row['mutation_scale']:.1f}",
             f"{row['mean']:.1f}", f"{row['std']:.1f}", f"{row['spread']:.3f}"]
            for row in m["ga_search"]
        ],
        [89, 91, 94, 92, 66, p.width - 432], padding=3.3,
    )
    p.paragraph(f"""
        The highest observed mean in this grid is {best_ga['mean']:.1f}, with population
        {best_ga['population']}, {best_ga['generations']} generations and mutation scale
        {best_ga['mutation_scale']:g}. This is an exploratory comparison of the displayed
        settings, not a held-out confirmation of the best configuration.
    """)
    p.figure(
        "worst_scenario.png",
        f"Figure 4. Lowest-margin input across the {runs} main simulator-GA runs, seed "
        f"{worst['seed']}: margin {worst['margin']:.3f}, deviation {worst['max_xte']:.1f} m, "
        f"reserve {100 * worst['reserve']:.1f}%{reserve_note}, completion {worst['time']:.1f} s and "
        f"hold {worst['hold_time']:.1f} s. Violations: "
        f"{', '.join(worst['violated_requirements'])}. It is not a global optimum.",
        max_height=184,
    )

    # Page 6: evidence-bounded interpretation, course learning and references.
    p.page()
    p.heading("4. Observations")
    p.paragraph(f"""
        <b>Yield and variety answer different questions.</b> The simulator-margin
        objective supplies graded feedback even on passing inputs. Its observed
        {ratio:.2f}-fold yield advantage supports using search to concentrate a testing
        budget in this model. Neural guidance further changes which inputs are chosen,
        but high yield and small within-run spread do not establish how many mechanisms
        were discovered. Table 5 provides a stricter, resolution-dependent view of
        outcome variety: the simulator GA's base-bin advantage over random search is
        {bin_ratio:.2f} times, smaller than its input-yield ratio.
        {bin_order_sentence} Passing random inputs remain useful for prevalence estimation.
    """)
    p.paragraph(f"""
        <b>Prediction remains fallible.</b> The selected MLP misses {cm[1][0]} of
        {test_failures} test failures at threshold {v['threshold']:g}.
        Simulator confirmation remains necessary for the search results. A useful
        missing baseline would score {neural_candidates:,} uniformly drawn grid inputs
        with the MLP and confirm the top {budget:,}; without that experiment, this
        comparison does not isolate the incremental value of genetic evolution
        within the neural-guided hunter.
    """)
    p.heading("5. Learning outcome")
    p.paragraph(f"""
        <b>Skills and tools.</b> The project combines vectorized simulation, requirement
        margins, reproducible data generation, stratified splitting, training-only
        preprocessing, imbalanced classification, validation-based model selection
        and budgeted evolutionary search. Tools include Python, NumPy, scikit-learn,
        Matplotlib and Jupyter. The standalone notebook supports a Google Colab
        workflow; local execution is the demonstrated reproduction path.
        <b>Dataset and topic.</b> The data comprise {d['scenarios']:,} synthetic mission
        scenarios. The principal lesson is that predicting failures, finding many
        failing inputs and demonstrating varied failure behavior are different tasks.
        Explicit accounting and precise labels are part of the experiment design.
    """)
    p.heading("6. Limitations and future work")
    p.paragraph(f"""
        The experiment has one route, one controller, fixed sensor-noise samples and
        only {runs} search seeds. Corridor checks occur at sampled times; the model
        does not prove continuous-time containment. Holding is perfect and power
        draw is constant. Negative reserve quantifies energy demand beyond the modeled
        battery budget, not physical negative charge. After depletion, the trajectory
        and completion time are diagnostic extrapolations because the dynamics continue.
        The approval assumption does not model a real operator.
        The outcome bins are descriptive and sensitive to width and origin.
        Future work could repeat each input over fresh disturbances, test other routes
        and controllers, add explicit novelty objectives and evaluate retraining on
        discovered failures with new held-out scenarios. A further step would compare the simulator with logged flights of a small quadcopter such as the DJI Neo 2. No such extension is claimed here.
    """)
    p.heading("Contribution and AI assistance")
    p.paragraph("""
        This is an individual project by myself, Ezekiel A. Mitchell. AI tool (Perplexity Deep Research) was used for research and technical review under the author's direction. The author is responsible for the content.
    """)
    p.heading("References")
    references = [
        "[1] A. G&eacute;ron, <i>Hands-On Machine Learning with Scikit-Learn, Keras, and "
        "TensorFlow</i>, 3rd ed. O'Reilly, 2022. Chapters 3 and 10.",
        '[2] J. Brownlee, "Simple Genetic Algorithm From Scratch in Python," '
        "Machine Learning Mastery, 2021. Course Homework 3 reference; the project "
        "uses two-point crossover.",
        '[3] F. Pedregosa et al., "Scikit-learn: Machine Learning in Python," '
        "<i>Journal of Machine Learning Research</i>, 12, pp. 2825-2830, 2011. "
        "https://www.jmlr.org/papers/v12/pedregosa11a.html",
        '[4] scikit-learn developers, "MLPClassifier," API documentation, '
        "accessed December 9, 2026. "
        "https://scikit-learn.org/1.8/modules/generated/sklearn.neural_network.MLPClassifier.html",
        '[5] scikit-learn developers, "average_precision_score," API documentation, '
        "accessed December 9, 2026. "
        "https://scikit-learn.org/1.8/modules/generated/sklearn.metrics.average_precision_score.html",
    ]
    for reference in references:
        p.paragraph(reference, style="reference")
    p.paragraph(
        f"<b>Project source location:</b> {REPO_URL}. The accompanying notebook, saved "
        "metrics and portable builders document this revised experiment.",
        style="reference",
    )
    p.build()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", type=Path, default=ROOT / "results" / "metrics.json")
    parser.add_argument("--output", type=Path, default=ROOT / "paper" / PDF_NAME)
    args = parser.parse_args()
    if not args.metrics.is_file():
        parser.error(f"Missing {args.metrics}; run failure_hunter.ipynb top to bottom first.")
    metrics = json.loads(args.metrics.read_text(encoding="utf-8"))
    write_paper(metrics, ROOT, args.output)


if __name__ == "__main__":
    main()

