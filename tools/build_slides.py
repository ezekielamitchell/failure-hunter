"""Builds the presentation from results/metrics.json and figures/.

Usage, from the project folder (after the notebook has been executed):
    python tools/build_slides.py                          # writes slides/failure-hunter-slides.pptx
    python tools/build_slides.py --colab <Colab URL>      # use a different Colab link on the GitHub slide
    python tools/build_slides.py --out <file.pptx> --github <repository URL>

Needs python-pptx, Pillow and qrcode (see requirements.txt). Every number comes from results/metrics.json.
"""
import argparse
import datetime
import json
from pathlib import Path

import qrcode
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parent.parent
parser = argparse.ArgumentParser()
parser.add_argument("--out", default=str(ROOT / "slides" / "failure-hunter-slides.pptx"))
parser.add_argument("--github", default="https://github.com/ezekielamitchell/failure-hunter")
parser.add_argument("--colab", default="", help="Colab URL; default opens the repository notebook in Colab")
args = parser.parse_args()
if not args.github.startswith("https://github.com/"):
    parser.error("--github must be the full repository URL")
if not args.colab:
    args.colab = args.github.replace("https://github.com/", "https://colab.research.google.com/github/") + "/blob/main/failure_hunter.ipynb"

M = json.loads((ROOT / "results" / "metrics.json").read_text())
FIGS = ROOT / "figures"
TITLE = "Failure Hunter: Finding the Scenarios That Break an Autonomous Mission"
AUTHOR = "Ezekiel A. Mitchell"

d = dict(M["dataset"])
d.update(test_failures=d["split_failures"]["test"], violations=d["by_requirement"],
         two_or_more_violations=d["multi_requirement_failures"])
lr_t, nn_t = M["models"]["logistic_regression"]["test"], M["models"]["mlp_test"]
sel, cm = M["models"]["mlp_selected"], M["models"]["mlp_confusion_matrix"]
aps = [r["average_precision"] for r in M["models"]["mlp_search"]]
BUDGET_N = M["config"]["ga"]["budget"]
h = {}
for name, r in ((k, v) for k, v in M["hunt"].items() if isinstance(v, dict) and "behavior_bins" in v):
    h[name] = dict(r, outcome_bins={k: v["mean"] for k, v in r["behavior_bins"].items()},
                   hit_rate=sum(r["raw_failures_per_run"]) / sum(r["simulator_evaluations_per_run"]),
                   model_rows_per_run=r["surrogate_evaluations_per_run"],
                   violations_pooled=r["by_requirement"], unique_failing_pooled=sum(r["found_per_run"]))
rs, gs, gn = h["Random search"], h["GA on the simulator"], h["GA on the neural network"]
ratio = gs["mean"] / rs["mean"]
ratio_bins = gs["outcome_bins"]["base"] / rs["outcome_bins"]["base"]
best_ga = max(M["ga_search"], key=lambda r: r["mean"])
w = M["worst_scenario"]
low = dict(seed=w["seed"], violations=w["violated_requirements"], hold_time=w["hold_time"], margin=w["margin"],
           parameters={p["name"]: w[p["name"]] for p in M["config"]["parameters"]})
acc = M["accounting"]
ledger = dict(dataset=acc["offline_dataset_simulator_evaluations"], search=acc["main_comparison_simulator_evaluations"],
              ga_grid=acc["additional_grid_simulator_evaluations"], visualization=acc["visualization_simulator_evaluations"])
hidden = "(" + ", ".join(str(v) for v in sel["hidden"]) + ")"
BUDGET = f"{BUDGET_N:,}"

# Theme: stone-white paper, near-black ink, one orange-red accent, serif titles, mono labels, thin rules.
def rgb(hex_):
    return RGBColor.from_string(hex_.lstrip("#").upper())

PAPER, INK, BODY, MUTED, RULE, ACCENT, WHITE = (rgb(c) for c in (
    "#f3f2ee", "#161616", "#2b2b2b", "#6f6e69", "#c9c8c2", "#ff3a0d", "#ffffff"))
HEAD = INK
SERIF, FONT, MONO = "Iowan Old Style", "Helvetica Neue", "IBM Plex Mono"  # serif as on thinkingmachines.ai; all ship with or are installed on this Mac
SIM = M["config"]["simulator"]


def blueprint(path):
    """White line drawing of the planned route and its geofence corridor, for the title panel."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch, Rectangle
    route, g = SIM["route"], SIM["geofence"]
    xs, ys = [p[0] for p in route], [p[1] for p in route]
    w, h = max(xs), max(ys)
    fig = plt.figure(figsize=(4.0, 4.6))
    ax = fig.add_axes([0, 0, 1, 1])
    for v in (0, w):
        for d in (-g, 0, g):
            ax.axvline(v + d, color="white", lw=.5, ls=(0, (1, 3)), alpha=.8)
    for v in (0, h):
        for d in (-g, 0, g):
            ax.axhline(v + d, color="white", lw=.5, ls=(0, (1, 3)), alpha=.8)
    ax.add_patch(FancyBboxPatch((0, 0), w, h, boxstyle="round,pad=%g,rounding_size=%g" % (g, g), fill=False, ec="white", lw=.8))
    ax.add_patch(Rectangle((g, g), w - 2 * g, h - 2 * g, fill=False, ec="white", lw=.8))
    ax.plot(xs, ys, color="white", lw=1.6)
    ax.plot(xs[:-1], ys[:-1], "s", color="white", ms=5)
    ax.set_xlim(-150, w + 150)
    ax.set_ylim(h / 2 - (w + 300) * 4.6 / 8, h / 2 + (w + 300) * 4.6 / 8)
    ax.set_axis_off()
    fig.savefig(path, dpi=200, transparent=True)
    plt.close(fig)


ROUTE_ART = FIGS / "title_route.png"
blueprint(ROUTE_ART)

for name, url in (("github_qr.png", args.github), ("colab_qr.png", args.colab)):
    qr = qrcode.QRCode(border=2, box_size=12)
    qr.add_data(url)
    qr.make_image(fill_color="#161616", back_color="#f3f2ee").save(str(FIGS / name))

prs = Presentation()
now = datetime.datetime.now()
core = prs.core_properties
core.author = core.last_modified_by = AUTHOR
core.title = TITLE
core.subject = "ECEGR 4750 Machine Learning I, final project"
core.created = core.modified = now
core.last_printed = now
core.revision = 1
core.keywords = core.comments = core.category = ""
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]
count = [0]
timing = []


def paint(s, color):
    fill = s.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def rule(s, x, y, w, color=RULE, weight=0.75):
    line = s.shapes.add_connector(1, Inches(x), Inches(y), Inches(x + w), Inches(y))
    line.line.color.rgb, line.line.width = color, Pt(weight)


A_NS = "http://schemas.openxmlformats.org/drawingml/2006/main"


def text(slide, x, y, w, h, lines, size=20, color=BODY, bold=False, bullet=False, space=8, font=None, track=0,
         align=None, leading=1.12):
    from lxml import etree
    from pptx.enum.text import PP_ALIGN
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    frame = box.text_frame
    frame.word_wrap = True
    frame.margin_left = frame.margin_right = frame.margin_top = frame.margin_bottom = 0
    for i, line in enumerate([lines] if isinstance(lines, str) else lines):
        para = frame.paragraphs[0] if i == 0 else frame.add_paragraph()
        run = para.add_run()
        run.text = line
        run.font.size, run.font.bold, run.font.name = Pt(size), bold, font or FONT
        run.font.color.rgb = color
        if track:
            run.font._element.set("spc", str(track))
        if font is None:
            para.line_spacing = leading
        para.space_after = Pt(space)
        if align == "right":
            para.alignment = PP_ALIGN.RIGHT
        if bullet:  # a real hanging bullet, so wrapped lines align with the text
            pPr = para._p.get_or_add_pPr()
            hang = int(Pt(size) * 1.1)
            pPr.set("marL", str(hang))
            pPr.set("indent", str(-hang))
            etree.SubElement(etree.SubElement(pPr, "{%s}buClr" % A_NS), "{%s}srgbClr" % A_NS).set("val", "FF3A0D")
            etree.SubElement(pPr, "{%s}buSzPct" % A_NS).set("val", "70000")
            etree.SubElement(pPr, "{%s}buFont" % A_NS).set("typeface", "Arial")
            etree.SubElement(pPr, "{%s}buChar" % A_NS).set("char", "■")
    return box


def slide(title, tag, notes, seconds):
    s = prs.slides.add_slide(BLANK)
    count[0] += 1
    paint(s, PAPER)
    rule(s, 0.6, 0.42, 12.13, INK, 1)
    text(s, 0.6, 0.52, 9, 0.35, tag.upper(), size=10, color=INK, font=MONO, track=140)
    text(s, 11.73, 0.52, 1.0, 0.35, "%02d" % count[0], size=10, color=ACCENT, font=MONO, track=140, align="right")
    text(s, 0.6, 0.84, 12.1, 0.9, title, size=36, color=HEAD, font=SERIF)
    rule(s, 0.6, 6.88, 12.13, RULE, 0.75)
    text(s, 0.6, 7.0, 4, 0.3, "FAILURE HUNTER", size=9, color=MUTED, font=MONO, track=140)
    text(s, 5.2, 7.0, 4, 0.3, "EZEKIEL A. MITCHELL", size=9, color=MUTED, font=MONO, track=140)
    text(s, 10.23, 7.0, 2.5, 0.3, "ECEGR 4750", size=9, color=MUTED, font=MONO, track=140, align="right")
    target = "Timing target: %d:%02d." % divmod(seconds, 60) if seconds else "Backup: show only if asked."
    s.notes_slide.notes_text_frame.text = " ".join(notes.split()) + "\n\n" + target
    if not seconds:
        s._element.set("show", "0")
    timing.append((count[0], title, seconds))
    return s


EXPERIMENT_FIGURES = {"mission_examples.png", "failure_map.png", "model_results.png", "hunt_results.png",
                      "worst_scenario.png"}


def picture(s, name, x, y, w=None, h=None):
    with Image.open(FIGS / name) as img:
        ratio_ = img.width / img.height
    if w and h:  # fit inside the box
        if w / h > ratio_:
            w = h * ratio_
        else:
            h = w / ratio_
    source = str(FIGS / name)
    if name in EXPERIMENT_FIGURES:  # saved on white for the README and paper; tint the white to the slide paper colour
        from io import BytesIO
        from PIL import ImageChops
        with Image.open(FIGS / name) as img:
            rgb = img.convert("RGB")
        source = BytesIO()
        ImageChops.multiply(rgb, Image.new("RGB", rgb.size, "#f3f2ee")).save(source, "PNG")
        source.seek(0)
    s.shapes.add_picture(source, Inches(x), Inches(y), Inches(w) if w else None, Inches(h) if h else None)


def table(s, rows, x, y, w, h, size=14, widths=None):
    """Open table: no fills, a heavy rule under the mono header, hairlines between rows."""
    from pptx.oxml.ns import qn
    from lxml import etree
    shape = s.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y), Inches(w), Inches(h))
    t = shape.table
    t.first_row = t.horz_banding = False
    style = shape._element.graphic.graphicData.tbl.tblPr.find(qn("a:tableStyleId"))
    if style is not None:
        style.text = "{2D5ABB26-0587-4C30-8999-92F81FD0307C}"  # "No Style, No Grid"
    from pptx.enum.text import MSO_ANCHOR
    for c, width in enumerate(widths or []):
        t.columns[c].width = Inches(width)
    head_h = 0.42
    t.rows[0].height = Inches(head_h)
    for r in range(1, len(rows)):
        t.rows[r].height = Inches(min((h - head_h) / (len(rows) - 1), 0.62))
    for r, row in enumerate(rows):
        for c, value in enumerate(row):
            cell = t.cell(r, c)
            cell.text = str(value).upper() if r == 0 else str(value)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.margin_top = cell.margin_bottom = Inches(0.05)
            run = cell.text_frame.paragraphs[0].runs[0]
            run.font.size, run.font.name = (Pt(max(size - 4, 9)), MONO) if r == 0 else (Pt(size), FONT)
            run.font.color.rgb = INK if r == 0 else BODY
            if r == 0:
                run.font._element.set("spc", "100")
            cell.margin_left = Inches(0.02)
            tcPr = cell._tc.get_or_add_tcPr()
            ns = "http://schemas.openxmlformats.org/drawingml/2006/main"
            for i, edge in enumerate(("lnL", "lnR", "lnT", "lnB")):
                ln = etree.SubElement(tcPr, "{%s}%s" % (ns, edge))
                tcPr.remove(ln)
                tcPr.insert(i, ln)
                draw = edge == "lnB" or (edge == "lnT" and r == 0)
                if draw:
                    heavy = r == 0
                    ln.set("w", str(12700 if heavy else 6350))
                    fill = etree.SubElement(ln, "{%s}solidFill" % ns)
                    etree.SubElement(fill, "{%s}srgbClr" % ns).set("val", "161616" if heavy else "C9C8C2")
                else:
                    ln.set("w", "0")
                    etree.SubElement(ln, "{%s}noFill" % ns)
            etree.SubElement(tcPr, "{%s}noFill" % ns)


# (0) title
s = prs.slides.add_slide(BLANK)
count[0] += 1
paint(s, PAPER)
for x0, head, body in ((0.9, "FH-01", "ECEGR 4750  MACHINE LEARNING I"), (4.6, "2026", "FINAL PROJECT  SEATTLE UNIVERSITY")):
    rule(s, x0, 0.75, 3.1, INK, 1)
    text(s, x0, 0.85, 3.1, 0.35, head, size=16, color=INK, font=MONO, track=60)
    text(s, x0, 1.22, 3.1, 0.3, body, size=9, color=MUTED, font=MONO, track=120)
big = text(s, 0.9, 1.95, 7.2, 2.4, ["Failure", "Hunter"], size=84, color=INK, font=SERIF, space=0)
for para in big.text_frame.paragraphs:
    para.line_spacing = 0.88
sub = text(s, 0.9, 4.6, 7.4, 0.9, "Finding the scenarios that break an autonomous mission.", size=21, color=BODY, font=SERIF)
sub.text_frame.paragraphs[0].runs[0].font.italic = True
panel = s.shapes.add_shape(1, Inches(8.55), Inches(0.75), Inches(3.9), Inches(5.35))
panel.fill.solid()
panel.fill.fore_color.rgb = ACCENT
panel.line.fill.background()
panel.shadow.inherit = False
s.shapes.add_picture(str(ROUTE_ART), Inches(8.55), Inches(1.1), Inches(3.9))
length = sum(((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** .5 for a, b in zip(SIM["route"][:-1], SIM["route"][1:]))
text(s, 8.7, 0.85, 2.2, 0.5, ["RTE-01", "LEN %s M" % f"{length:,.0f}"], size=9, color=WHITE, font=MONO, track=100, space=0)
text(s, 10.75, 0.85, 1.6, 0.5, ["GEOFENCE", "%.0f M" % SIM["geofence"]], size=9, color=WHITE, font=MONO, track=100, space=0)
text(s, 8.7, 5.55, 3.6, 0.5, ["MODE  SIMULATED", "%s SCENARIOS" % f"{d['scenarios']:,}"], size=9, color=WHITE, font=MONO, track=100, space=0)
text(s, 0.9, 5.8, 3, 0.4, "+          +", size=20, color=INK, font=MONO)
rule(s, 0.9, 6.55, 11.55, INK, 1)
for x0, word in ((0.9, "EZEKIEL A. MITCHELL"), (4.6, "SYNTHETIC"), (7.4, "SOFTWARE ONLY")):
    text(s, x0, 6.68, 3.2, 0.35, word, size=11, color=INK, font=MONO, track=140)
text(s, 9.45, 6.68, 3.0, 0.35, "2026-12-09", size=11, color=INK, font=MONO, track=140, align="right")
s.notes_slide.notes_text_frame.text = (
    "Introduce the question: can machine learning find the scenarios that make a simulated mission fail at a "
    "higher rate than random testing? Say up front that everything is synthetic and the simulator is a toy.\n\n"
    "Timing target: 0:20.")
timing.append((1, "Title", 20))

# (1) problem, dataset, task
s = slide("Failures are rare, so random testing finds few", "1  Problem statement, dataset, task", f"""
Establishes the problem. A scenario is nine numbers. The simulator scores each flight against three
requirements: stay within 50 m of the route, finish with 15 percent battery, finish within 230 s. Of
{d['scenarios']:,} random scenarios, {d['failures']:,} fail ({100 * d['failure_rate']:.1f} percent). Passing runs still
tell you how the vehicle behaves where it was sampled, but random testing has a low failure yield. Two tasks:
classify failure from the nine numbers, and search for failing inputs on a fixed budget.
Qualification: the labels are deterministic outputs of my simulator, not real flights. The photos are a DJI Neo 2, the
real small quadcopter I had in mind as a reference. I did not benchmark the simulator against it: no flight data is
used.""", 60)
text(s, 0.6, 1.8, 5.8, 0.3, "WHY IT MATTERS", size=10, color=ACCENT, font=MONO, track=140)
why = text(s, 0.6, 2.1, 5.8, 1.3, "The tests that matter most are the rare ones where the vehicle fails. "
           "Random testing spends about %.0f%% of its effort on flights that pass." % (100 * (1 - d["failure_rate"])),
           size=19, color=INK, font=SERIF)
text(s, 0.6, 3.6, 5.8, 3.1, [
    "Goal: aim a fixed testing budget at the scenarios most likely to fail.",
    "Scenario: nine numbers (wind, gusts, sensor errors, link dropout, payload, battery health).",
    "Dataset: %s random scenarios from a synthetic toy simulator. %s fail (%.1f%%)." % (
        f"{d['scenarios']:,}", f"{d['failures']:,}", 100 * d["failure_rate"]),
    "Two tasks: predict failure from the nine numbers, then find failing scenarios with %s more simulations." % BUDGET,
], size=16, bullet=True, space=10)
picture(s, "mission_examples.png", 6.7, 1.75, w=6.0)
picture(s, "motivation_quadcopter.jpg", 6.7, 4.65, h=1.55)
picture(s, "motivation_quadcopter_flight.jpg", 8.92, 4.65, h=1.55)
text(s, 11.15, 4.65, 1.6, 0.5, ["REFERENCE", "VEHICLE"], size=9, color=INK, font=MONO, track=140, space=0)
text(s, 11.15, 5.1, 1.6, 1.1, "DJI Neo 2", size=13, color=BODY)
text(s, 6.7, 6.3, 6.0, 0.4, "Shown for context. No flight data is used, and the simulator is not benchmarked against it.", size=10, color=MUTED)

# (2) approach
s = slide("Simulate, label, learn, hunt", "2  Approach", """
Establishes the pipeline, one row per step. The approval rule: the simulator assumes immediate operator
approval when communication is available. During an outage at the approval gate the vehicle holds until
communication returns. It is a timer on the link, not a model of a human decision. Losing the link costs time
and battery, and that can cause energy and time violations.""", 50)
table(s, [
    ["Step", "What it does", "Output"],
    ["1. Simulate", "Fly a 1,400 m survey under wind, sensor error, a link dropout, payload and battery wear", "Pass or fail, three flags, a margin"],
    ["2. Label", "Draw %s random scenarios and score each one" % f"{d['scenarios']:,}", "Dataset, %.1f%% failures" % (100 * d["failure_rate"])],
    ["3. Learn", "Train classifiers to predict failure from the nine numbers", "Failure probability"],
    ["4. Hunt", "Search for failures with a genetic algorithm on %s more simulations" % BUDGET, "Unique failing inputs"],
], 0.6, 1.9, 12.1, 3.2, size=16, widths=[1.9, 6.8, 3.4])
text(s, 0.6, 5.5, 12.1, 1.2, [
    "Approval rule: approval is assumed immediate when the link is up. During an outage at the approval "
    "gate, the vehicle holds until the link returns."], size=16, color=MUTED)

# (3) ML methods
s = slide("Three methods from this course", "3  ML methods used", """
Establishes which course methods are used and where each came from. Logistic regression is the baseline.
The multilayer perceptron is the main classifier and also the fitness for one hunter. The genetic algorithm
is the Homework 3 algorithm with 12 bits per parameter. It is used two ways: on the simulator's margin, and
on the network's predicted failure probability.""", 50)
table(s, [
    ["Method", "Role here", "Course source"],
    ["Logistic regression", "Baseline classifier", "Géron, Chapters 3 and 4"],
    ["Neural network (MLP)", "Main classifier, and the fitness for one hunter", "Homework 4; Géron, Chapter 10"],
    ["Genetic algorithm", "Searches the scenario space for failures", "Homework 3 (Brownlee tutorial)"],
], 0.6, 1.9, 12.1, 2.4, size=16, widths=[3.0, 5.4, 3.7])
text(s, 0.6, 4.7, 12.1, 2.0, [
    "Genetic algorithm: 12 bits per parameter, tournament selection, two-point crossover (0.9), bit-flip mutation.",
    "Two versions: one minimizes the simulator's margin, one maximizes the network's predicted failure probability.",
    "Baseline for the hunt: uniform random search.",
], size=17, bullet=True)

# (4) hyperparameters
grid = {(r["population"], r["generations"], r["mutation_scale"]): r["mean"] for r in M["ga_search"]}
shapes_ = sorted({(r["population"], r["generations"]) for r in M["ga_search"]})
muts = sorted({r["mutation_scale"] for r in M["ga_search"]})
s = slide("Hyperparameters explored", "4  Hyper-parameters explored", f"""
Left: twelve network settings, three hyperparameters. Each network stops early on an internal 10 percent
holdout of the training set using accuracy, which is scikit-learn's built-in rule. The choice among the twelve
is separate: highest average precision on the validation set. Right: the genetic algorithm at a fixed
{BUDGET}-simulation budget. More generations find more unique failing inputs; the best cell is
{best_ga['mean']:.0f}. This grid is exploratory. The main comparison uses population 50, 20 generations,
mutation 1.0, fixed beforehand. The full grid with spread is in the backup slides.""", 50)
text(s, 0.6, 1.7, 5.9, 0.4, "NEURAL NETWORK: 12 SETTINGS", size=12, color=INK, font=MONO, track=140)
table(s, [["Hyperparameter", "Values"],
          ["Hidden layers", "(32), (64, 64), (128, 64, 32)"],
          ["L2 penalty (alpha)", "0.0001, 0.01"],
          ["Initial learning rate", "0.001, 0.01"]], 0.6, 2.2, 5.9, 1.8, size=15, widths=[2.6, 3.3])
text(s, 0.6, 4.3, 5.9, 2.2, [
    "Selected on validation: %s, alpha %s, rate %s" % (hidden, sel["alpha"], sel["learning_rate"]),
    "Validation average precision ranged from %.2f to %.2f" % (min(aps), max(aps)),
], size=16, bullet=True)
text(s, 6.9, 1.7, 5.9, 0.4, "GENETIC ALGORITHM: UNIQUE FAILING INPUTS", size=12, color=INK, font=MONO, track=140)
table(s, [["Population x generations"] + ["Mutation %.1f" % m for m in muts]] + [
    ["%d x %d" % shape] + ["%.0f" % grid[shape + (m,)] for m in muts] for shape in shapes_],
    6.9, 2.2, 5.9, 2.0, size=15, widths=[2.6, 1.1, 1.1, 1.1])
text(s, 6.9, 4.5, 5.9, 2.0, [
    "9 settings, 5 runs each, %s simulations per run" % BUDGET,
    "Main comparison uses 50 x 20, mutation 1.0, fixed beforehand",
], size=16, bullet=True)

# (5) metrics
s = slide("Accuracy would mislead here", "5  Performance metrics used", f"""
Defines the metrics. Classifier: precision, recall and F1 at a fixed 0.5 threshold, ROC AUC, and average
precision, which is a summary of the precision-recall curve. Hunt: unique failing inputs means failing
scenarios with different bitstrings, counted within a run. They are not separate failure mechanisms: one bit
moves a parameter by about 0.02 percent of its range. So I also count outcome bins: occupied bins of which
requirements were violated, route deviation (10 m), final reserve (0.05), completion time (10 s) and hold time
(5 s). The widths were fixed before comparing hunters. It is coarse behavioral variety, not root causes.""", 60)
text(s, 0.6, 1.95, 11.2, 4.8, [
    "Always answering \"pass\" would be about %.0f%% accurate and find nothing." % (100 * (1 - d["failure_rate"])),
    "Classifier: precision, recall, F1 (threshold 0.5), ROC AUC, and average precision, a summary of the precision-recall curve.",
    "Hunt, count: unique failing inputs in %s simulations, mean of five seeds." % BUDGET,
    "Hunt, variety: outcome bins. Which requirements were violated, plus binned route deviation, reserve, time and hold.",
    "Unique inputs can be near-duplicates, so the count and the variety are always shown together.",
], size=22, bullet=True, space=20)

# (6) final model selection
s = slide("Model selected on validation data", "6  Final model selection", f"""
Establishes how the final model was chosen and how it did. The network was picked by validation average
precision, not by any test number. Test set: {d['test']:,} scenarios with {d['test_failures']} failures, held out
from model and threshold selection. The network's average precision is {nn_t['average_precision']:.2f} against
{lr_t['average_precision']:.2f} for logistic regression. At the untuned 0.5 threshold it catches {cm[1][1]} of
{d['test_failures']} failures with {cm[0][1]} false alarms and misses {cm[1][0]}. Qualification: recall at 0.5
is modest, so the model guides testing and does not replace the simulator.""", 60)
table(s, [
    ["Test set", "Precision", "Recall", "F1", "ROC AUC", "Avg precision"],
    ["Logistic regression"] + ["%.3f" % lr_t[k] for k in ("precision", "recall", "f1", "roc_auc", "average_precision")],
    ["Neural network"] + ["%.3f" % nn_t[k] for k in ("precision", "recall", "f1", "roc_auc", "average_precision")],
], 0.6, 1.75, 12.1, 1.4, size=15, widths=[3.2, 1.7, 1.7, 1.7, 1.7, 2.1])
text(s, 0.6, 3.6, 5.6, 3.2, [
    "Chosen by validation average precision: hidden layers %s, alpha %s, learning rate %s." % (hidden, sel["alpha"], sel["learning_rate"]),
    "Catches %d of %d test failures with %d false alarms in %s passing missions." % (
        cm[1][1], d["test_failures"], cm[0][1], f"{cm[0][0] + cm[0][1]:,}"),
    "Misses %d failures at the 0.5 threshold, so it guides testing and does not replace the simulator." % cm[1][0],
], size=16, bullet=True)
picture(s, "model_results.png", 6.4, 3.4, w=6.4)

# (7) experimental setup
s = slide("Same simulation budget for every hunter", "7  Experimental setup", f"""
Establishes that the comparison is fair on simulations. Every hunter gets exactly {BUDGET} simulated scenarios
per run, counted by a ledger inside the simulator, repeats included. The genetic algorithm on the simulator
reuses the outputs of its fitness evaluations, so nothing is simulated twice. The network-guided hunter spends
its {BUDGET} on confirming candidates. Its other costs are separate: {d['train']:,} training scenarios and
{gn['model_rows_per_run'][0]:,} network evaluations per run. The {d['scenarios']:,} dataset simulations are an
offline cost outside the budget.""", 50)
table(s, [
    ["Hunter", "How it spends %s simulations" % BUDGET],
    ["Random search", "%s scenarios drawn uniformly" % BUDGET],
    ["GA on the simulator", "Population 50, 20 generations, fitness = mission margin"],
    ["GA on the neural network", "%s network evaluations pick %s distinct candidates, which are then simulated" % (
        f"{gn['model_rows_per_run'][0]:,}", BUDGET)],
], 0.6, 1.9, 12.1, 2.3, size=16, widths=[3.4, 8.7])
text(s, 0.6, 4.6, 12.1, 2.2, [
    "Data: %s scenarios, split %s / %s / %s, stratified, seed 42." % (f"{d['scenarios']:,}", f"{d['train']:,}", f"{d['valid']:,}", f"{d['test']:,}"),
    "Every hunter is run five times, seeds 1 to 5. Simulated rows are counted by a ledger in the simulator.",
    "Separate costs: the %s dataset simulations, and the network's training." % f"{d['scenarios']:,}",
], size=17, bullet=True)

# (8) key results
s = slide("%.0f unique failing inputs against %.0f" % (gs["mean"], rs["mean"]), "8  Key results", f"""
The headline and its limit together. The genetic algorithm on the simulator found {ratio:.0f} times as many
unique failing inputs as random search under the same additional simulator budget: {gs['mean']:.1f} against
{rs['mean']:.1f}. Many are near-duplicates. By outcome bins the gain is about {ratio_bins:.0f} times:
{gs['outcome_bins']['base']:.0f} against {rs['outcome_bins']['base']:.0f}. The network-guided hunter failed on
{100 * gn['hit_rate']:.0f} percent of its confirmation runs, but its failures fill {gn['outcome_bins']['base']:.1f}
outcome bins per run: concentrated inputs with nearly the same outcome. All of its failing inputs violate
energy, and {gn['violations_pooled']['geofence']:,} of {gn['unique_failing_pooled']:,} also violate the geofence.
These are means of five runs with duplicates removed within each run.""", 90)
picture(s, "hunt_results.png", 0.6, 1.75, w=7.6)
table(s, [["Hunter", "Unique", "Outcome bins"],
          ["Random", "%.0f" % rs["mean"], "%.0f" % rs["outcome_bins"]["base"]],
          ["GA, simulator", "%.0f" % gs["mean"], "%.0f" % gs["outcome_bins"]["base"]],
          ["GA, network", "%.0f" % gn["mean"], "%.1f" % gn["outcome_bins"]["base"]]], 8.6, 1.85, 4.13, 2.3, size=16,
      widths=[1.63, 0.9, 1.6])
rule(s, 0.6, 4.9, 12.13, RULE, 0.75)
for x0, head, body in (
        (0.6, "Yield", "The GA on the simulator finds %.0f times the unique failing inputs of random search." % ratio),
        (4.75, "Variety", "By outcome bins its gain is about %.0f times. The GA on the network hits %.0f%% of the time but lands in nearly one outcome." % (ratio_bins, 100 * gn["hit_rate"])),
        (8.9, "Caveat", "Unique inputs are not separate failure mechanisms.")):
    text(s, x0, 5.1, 3.7, 0.3, head.upper(), size=10, color=ACCENT, font=MONO, track=140)
    text(s, x0, 5.45, 3.7, 1.3, body, size=16)

s = slide("Lowest margin in five GA runs", "8  Key results", f"""
One concrete failure. This is the lowest-margin scenario across the five main simulator-GA runs, found with
seed {low['seed']}. It violates {', '.join(low['violations'])}. The vehicle holds at the gate for
{low['hold_time']:.1f} s while the link is down, which costs battery and time. It was picked from results the
runs already had and replayed once for this plot. It is the lowest of {5 * BUDGET_N:,} evaluations, not a
global worst case.""", 30)
picture(s, "worst_scenario.png", 0.6, 1.7, h=4.9)
LABELS = {"wind_speed": "Wind speed (m/s)", "wind_dir": "Wind direction (degrees)", "gust_amp": "Gust amplitude (m/s)",
          "gps_noise": "Position noise (m)", "compass_bias": "Compass bias (degrees)", "dropout_start": "Dropout start (s)",
          "dropout_duration": "Dropout duration (s)", "payload": "Payload (0 to 1)", "battery_health": "Battery health"}
table(s, [["Parameter", "Value"]] + [[LABELS.get(k, k), "%.2f" % v] for k, v in low["parameters"].items()], 7.4, 1.7, 5.2, 4.0,
      size=13, widths=[3.0, 2.2])
text(s, 7.4, 5.85, 5.2, 1.0, [
    "Margin %.2f. Violates %s." % (low["margin"], ", ".join(low["violations"])),
    "Found with seed %d. Not a global worst case." % low["seed"]], size=14, color=MUTED, space=4)

# live demo
s = slide("Live demo", "Notebook", """
Switch to the notebook, section 9. Cell 1: one scenario in the demo dictionary. Read out the network's
predicted failure probability, then the simulator's verdict and the path. Change one value, for example the
wind speed to 3, and run it again. Cell 2: one fresh hunt with seed 2026, which is not one of the five reported
seeds, against random search on the same 1,000 simulations. It prints the two final counts. If the notebook is
slow or offline, the saved outputs in the notebook show the same cells.""", 150)
text(s, 0.6, 2.0, 11.2, 4.5, [
    "Open failure_hunter.ipynb, section 9 (live demo).",
    "Cell 1: one scenario. The network's predicted failure probability, then the simulator's verdict and path.",
    "Change one value in the scenario and run it again.",
    "Cell 2: one fresh hunt (seed 2026) against random search. It prints the two final counts.",
], size=24, bullet=True, space=24)

# (9) conclusion
s = slide("Conclusion", "9  Conclusion", f"""
Summarizes what the evidence supports. The genetic algorithm raised the failure yield by a large factor on
the same simulation budget, with the caveat about near-duplicates. The network is a better classifier than
logistic regression on average precision. Searching on the network gave a very high hit rate and little
variety. I did not time the hunters and did not run the baseline that ranks random candidates with the
network, so I make no claim about speed or about how much the genetic algorithm adds to the network's
ranking. Everything is a toy simulator. A natural next step is to compare the simulator with logged flights of a
small quadcopter such as the DJI Neo 2; that has not been done.""", 50)
text(s, 0.6, 1.95, 11.2, 4.8, [
    "On %s simulations the genetic algorithm found %.0f unique failing inputs. Random search found %.0f." % (BUDGET, gs["mean"], rs["mean"]),
    "By outcome bins, a coarse measure of variety, the gain is about %.0f times, not %.0f." % (ratio_bins, ratio),
    "The neural network reaches average precision %.2f, against %.2f for logistic regression." % (
        nn_t["average_precision"], lr_t["average_precision"]),
    "Searching on the network: %.0f%% hit rate, but the least varied failures of the three hunters." % (100 * gn["hit_rate"]),
    "A synthetic, deterministic toy simulator. No evidence about any real vehicle.",
    "Next step: compare the simulator with logged flights of a small quadcopter.",
], size=20, bullet=True, space=13)

# (10) GitHub
s = slide("Code, paper and slides", "10  GitHub", """
The repository holds the notebook, the paper, these slides, the figures, and metrics.json with every number
quoted here. The QR code points to the repository.""", 15)
text(s, 0.6, 2.0, 6.6, 0.3, "REPOSITORY", size=10, color=ACCENT, font=MONO, track=140)
text(s, 0.6, 2.3, 6.6, 0.8, args.github.replace("https://", ""), size=22, color=INK, font=SERIF)
text(s, 0.6, 3.1, 6.6, 0.3, "RUN IT IN COLAB", size=10, color=ACCENT, font=MONO, track=140)
text(s, 0.6, 3.4, 6.6, 0.6, args.colab.replace("https://", ""), size=9, color=MUTED, font=MONO)
text(s, 0.6, 4.4, 6.6, 2.3, [
    "failure_hunter.ipynb: the full project, with saved outputs",
    "paper/: the written report",
    "figures/ and results/metrics.json: every plot and number in this deck",
], size=17, bullet=True)
for x0, name, label, sub in ((7.75, "github_qr.png", "GitHub", "Code, paper, slides"),
                             (10.33, "colab_qr.png", "Colab", "Open and run the notebook")):
    picture(s, name, x0, 2.0, w=2.4)
    text(s, x0, 4.5, 2.4, 0.3, label.upper(), size=11, color=INK, font=MONO, track=140)
    text(s, x0, 4.8, 2.4, 0.4, sub, size=12, color=MUTED)

# (11) design choices, challenges, lessons, skills
s = slide("Choices, challenges, lessons, skills", "11  Reflection", """
Design choices: a synthetic simulator gives deterministic labels without manual annotation; the margin gives
the search a slope before it sees a failure; a fixed budget and five seeds keep the comparison fair.
Challenges: tuning the requirements so failures are rare but findable; rare failures make accuracy useless;
and a review found accounting and definition errors that I had to correct and rerun. Lessons: a count of
failing inputs is not a count of different failures; a surrogate changes what you find; define the metric
before comparing methods. Skills: vectorized simulation, imbalanced classification, model selection, genetic
algorithms.""", 60)
blocks = [
    ("Design choices", ["Synthetic simulator: deterministic labels, no manual annotation",
                        "Margin as fitness, so the search has a slope to follow",
                        "Fixed budget and five seeds"]),
    ("Challenges", ["Making failures rare but findable", "Rare failures make accuracy useless",
                    "Counting the budget and defining \"different\" correctly"]),
    ("Lessons", ["Count and variety are different goals", "A surrogate changes what a search finds",
                 "Define the metric before comparing methods"]),
    ("Skills", ["Vectorized simulation in NumPy", "Imbalanced classification and model selection",
                "Genetic algorithms and search experiments"]),
]
for i, (title, items) in enumerate(blocks):
    x, y = 0.6 + (i % 2) * 6.2, 1.75 + (i // 2) * 2.55
    text(s, x, y, 5.9, 0.4, title.upper(), size=12, color=INK, font=MONO, track=140)
    text(s, x, y + 0.5, 5.9, 1.9, items, size=17, bullet=True, space=6)

# backup slides (hidden in the slide show)
s = slide("Which requirements were violated", "Backup A", f"""
Unique failing inputs pooled over the five runs of each hunter, with the number violating each requirement.
One input can violate several requirements, so the three columns overlap and do not add up to the total. In
the dataset, {d['two_or_more_violations']} of {d['failures']:,} failures violate two or more requirements.
Simulation ledger for the verified run: {ledger['dataset']:,} dataset, {ledger['search']:,} main comparison,
{ledger['ga_grid']:,} additional for the hyperparameter grid, {ledger['visualization']} plot replays.""", 0)
table(s, [["Source", "Failing inputs", "Geofence", "Energy", "Time"],
          ["Random dataset (%s)" % f"{d['scenarios']:,}", f"{d['failures']:,}"] + [f"{d['violations'][k]:,}" for k in ("geofence", "energy", "time")]] + [
    [name + ", 5 runs", f"{r['unique_failing_pooled']:,}"] + [f"{r['violations_pooled'][k]:,}" for k in ("geofence", "energy", "time")]
    for name, r in (("Random search", rs), ("GA on the simulator", gs), ("GA on the neural network", gn))],
    0.6, 1.9, 12.1, 2.6, size=16, widths=[4.6, 2.3, 1.8, 1.7, 1.7])
text(s, 0.6, 4.9, 12.1, 1.8, [
    "The three requirement columns overlap: one input can violate more than one requirement.",
    "Simulations in the verified run: %s dataset, %s main comparison, %s more for the hyperparameter grid." % (
        f"{ledger['dataset']:,}", f"{ledger['search']:,}", f"{ledger['ga_grid']:,}"),
], size=17, bullet=True)

s = slide("Genetic algorithm grid", "Backup B", f"""
The full exploratory grid: nine settings, five runs each, {BUDGET} simulations per run. More generations give
more unique failing inputs. Larger populations and higher mutation give a wider input spread. The main
comparison did not use the best row of this table, and the best row has no confirmation on unseen seeds.""", 0)
table(s, [["Population x generations", "Mutation", "Unique failing inputs", "Std", "Spread"]] + [
    ["%d x %d" % (r["population"], r["generations"]), "%.1f" % r["mutation_scale"], "%.1f" % r["mean"],
     "%.1f" % r["std"], "%.3f" % r["spread"]] for r in M["ga_search"]],
    0.6, 1.7, 12.1, 4.9, size=14, widths=[3.9, 1.8, 3.2, 1.5, 1.7])

# Speaker notes: a plain spoken script for each slide, in slide order. These replace the notes set above.
SCRIPT = [
    f"""Hi, I'm Ezekiel. My project is called Failure Hunter. The question is simple: if a machine is going to fail,
can I find out how, faster than by guessing? Everything you will see is a computer simulation. No real aircraft
was tested.""",
    f"""Why does this matter? Before you trust a machine to fly on its own, you test it. But testing takes time,
and the tests that teach you the most are the ones where it fails. Those are rare. This matters anywhere a machine
works on its own and a failure is costly: search and rescue, inspection, public safety, defense. Picture a small drone flying a
rectangle and coming back. Most days that works. Some days it does not: too much wind, a weak battery, a lost radio
link. I describe each day with nine numbers. I made {d['scenarios']:,} random days and let my simulator fly each one.
Only {d['failures']:,} failed. That is about 5 in 100. So if you test at random, you spend 95 percent of your time
watching things go right. My goal is to point the same testing effort at the days most likely to go wrong. The
photos show a DJI Neo 2, the kind of small drone I had in mind. I did not use any data from it.""",
    f"""Here is the plan in four steps. First, simulate a flight. Second, label it pass or fail. A flight fails if it
strays more than 50 meters from the route, lands with less than 15 percent battery, or takes too long. Third, teach
a model to guess pass or fail from the nine numbers. Fourth, go hunting for failures on purpose. One rule to know:
before the third leg the drone needs a go-ahead over the radio. If the radio is down, it waits, and waiting burns
battery and time.""",
    f"""I used three methods from this class. Logistic regression is the simple baseline. A neural network is the
stronger model. And a genetic algorithm does the hunting. A genetic algorithm works like breeding: start with
random scenarios, keep the ones closest to failing, mix them, change them a little, and repeat. I ran it two ways:
once scored by the real simulator, and once scored by the neural network's guess.""",
    f"""I tried different settings. For the neural network I tried twelve combinations of size and learning speed and
kept the one that did best on data it had not trained on. For the genetic algorithm I tried nine combinations.
Smaller groups over more rounds found more failures. For the main comparison I picked a middle setting ahead of
time, so I am not just showing my best case.""",
    f"""How do I score this? Accuracy is a trap. A model that always says pass would be 95 percent accurate and
would find zero failures. So I look at how many real failures the model catches and how often its alarms are
right. For the hunt I count two things: how many different failing scenarios it found, and how different those
failures really are from each other. I always show those two numbers together.""",
    f"""This is the model I ended up with. On {d['test']:,} flights it had never seen, there were {d['test_failures']} real
failures. The neural network caught {cm[1][1]} of them and missed {cm[1][0]}, with only {cm[0][1]} false alarms. That beats
the simple baseline. But it still misses almost half, so I treat it as a guide for where to look, not as a
replacement for the simulator.""",
    f"""To keep it fair, every method gets the same budget: exactly {BUDGET} simulated flights per run. Random search
just tries {BUDGET} random scenarios. The genetic algorithm spends its {BUDGET} learning as it goes. The third method
lets the neural network pick its best {BUDGET} guesses, and then I check those in the simulator. I ran each method five
times with different random seeds.""",
    f"""Here is the main result. With the same {BUDGET} flights, random search found about {rs['mean']:.0f} failures. The
genetic algorithm found about {gs['mean']:.0f}. That is {ratio:.0f} times more. But many of those are near copies of
each other. When I group failures that behave alike, the gain is about {ratio_bins:.0f} times, which is still a lot. The
neural network version failed every single time, but it kept finding nearly the same failure again and again. So
more is not the same as more variety.""",
    f"""This is the worst single case the hunt found. Strong wind, a heavy load, a worn battery, and a radio dropout
right at the checkpoint. The drone waits almost a minute for the link to come back. It drifts outside the corridor,
runs out of battery, and finishes late. It breaks all three rules at once. It is the worst of {5 * BUDGET_N:,} flights
I tried, not the worst case possible.""",
    f"""Now the live part. In the notebook, the first cell sets up one scenario. I will read you what the neural
network predicts, then let the simulator fly it and show the path. Then I will change one number, like the wind,
and run it again so you can see the result change. The second cell runs a fresh hunt against random search and
prints how many failures each one found. If anything is slow, the saved results are already in the notebook.""",
    f"""To wrap up. Searching on purpose found far more failures than guessing: about {gs['mean']:.0f} against {rs['mean']:.0f}.
Measured by variety, the gain is closer to {ratio_bins:.0f} times. The neural network is the better predictor, but hunting
with it alone gives you the same failure over and over. And this is a toy simulator, so it says nothing about a
real aircraft. The natural next step would be to compare it against logged flights of a small drone.""",
    f"""Everything is on GitHub: the notebook, the paper, these slides and every number I showed. There are two QR
codes. The left one opens the GitHub repository. The right one opens the notebook in Google Colab, where you can
run it yourself.""",
    f"""A few reflections. I built my own simulator so I could get clean labels without collecting data. The hard
parts were making failures rare but still findable, and counting things honestly. A review caught mistakes in how I
was counting, and I fixed them and reran everything. My biggest lesson: decide how you will measure success before
you compare methods. Thank you. I am happy to take questions.""",
    f"""Backup, only if asked. This table shows which rules were broken. A single flight can break more than one
rule, so the columns overlap and do not add up to the total. In the random data, {d['two_or_more_violations']} of the
{d['failures']:,} failures broke two or more rules.""",
    f"""Backup, only if asked. This is the full table of genetic algorithm settings I tried. The best row found about
{best_ga['mean']:.0f} failures. I did not use that row for my headline number, because I picked my setting before
looking at this table.""",
]
assert len(SCRIPT) == len(prs.slides), (len(SCRIPT), len(prs.slides))
for (n, _, seconds), sl, script in zip(timing, prs.slides, SCRIPT):
    sl.notes_slide.notes_text_frame.text = " ".join(script.split()) if seconds else ""  # hidden backups carry no notes

Path(args.out).parent.mkdir(parents=True, exist_ok=True)
prs.save(args.out)
total = sum(t[2] for t in timing)
print("saved", args.out, count[0], "slides; main talk %d:%02d" % divmod(total, 60))
for n, title, seconds in timing:
    print("  %2d  %-52s %s" % (n, title[:52], "%d:%02d" % divmod(seconds, 60) if seconds else "backup"))
