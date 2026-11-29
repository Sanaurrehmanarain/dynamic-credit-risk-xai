
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import (
    FancyBboxPatch,
    Rectangle,
    FancyArrowPatch,
)

from reportlab.lib.pagesizes import A4
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    PageTemplate,
    Flowable,
)
from reportlab.graphics import renderPDF
from svglib.svglib import svg2rlg

AUTHOR = "Sana Ur Rehman Arain"
VERSION_DATE = "22 November 2026"

DOC_TITLE = (
    "Dynamic Expected-Loss Optimization in Credit Risk"
)

REPOSITORY = (
    "https://github.com/sanaurrehmanarain/"
    "dynamic-credit-risk-xai"
)

OUTPUT_DIR = Path(__file__).resolve().parents[1]

FIGURES_DIR = OUTPUT_DIR / "reports" / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

SVG_FILE = (
    FIGURES_DIR
    / "Solution_Design_Document_Dynamic_Expected_Loss_Credit_Risk.svg"
)

PDF_FILE = (
    OUTPUT_DIR
    / "Solution_Design_Document_Dynamic_Expected_Loss_Credit_Risk.pdf"
)

# Exact A4 dimensions
A4_WIDTH_IN = 210 / 25.4
A4_HEIGHT_IN = 297 / 25.4

PAGE_WIDTH = 100
PAGE_HEIGHT = PAGE_WIDTH * 297 / 210

NAVY = "#142B43"
INK = "#24384B"
MUTED = "#637589"

TEAL = "#147D78"
TEAL_LIGHT = "#E8F4F2"

BLUE_LIGHT = "#EDF3F8"
PALE = "#F5F7FA"

WHITE = "#FFFFFF"
BORDER = "#DCE4EC"

GOLD = "#B98742"
GOLD_LIGHT = "#F8F2E8"

RED = "#A84E4E"

matplotlib.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 6,
    "svg.fonttype": "none",
    "svg.hashsalt": "credit-risk-solution-design",
    "pdf.fonttype": 42,
    "axes.unicode_minus": False,
})


fig = plt.figure(
    figsize=(A4_WIDTH_IN, A4_HEIGHT_IN),
    dpi=300,
    facecolor=WHITE,
)

ax = fig.add_axes([0, 0, 1, 1])

ax.set_xlim(0, PAGE_WIDTH)
ax.set_ylim(PAGE_HEIGHT, 0)
ax.axis("off")

def put(
    x,
    y,
    content,
    size=6.0,
    color=INK,
    weight="normal",
    ha="left",
    va="top",
    linespacing=1.12,
    url=None,
):
    """Place text using top-down page coordinates."""

    kwargs = {}

    if url:
        kwargs["url"] = url

    return ax.text(
        x,
        y,
        content,
        fontsize=size,
        color=color,
        fontweight=weight,
        ha=ha,
        va=va,
        linespacing=linespacing,
        zorder=5,
        **kwargs,
    )


def rounded_box(
    x,
    y,
    width,
    height,
    face=WHITE,
    edge=BORDER,
    radius=1.1,
    linewidth=0.65,
):
    """Draw a rounded vector card."""

    patch = FancyBboxPatch(
        (x, y),
        width,
        height,
        boxstyle=(
            f"round,pad=0.0,rounding_size={radius}"
        ),
        facecolor=face,
        edgecolor=edge,
        linewidth=linewidth,
        zorder=1,
    )

    ax.add_patch(patch)
    return patch


def section_heading(x, y, label):
    put(
        x,
        y,
        label,
        size=6.4,
        color=NAVY,
        weight="bold",
    )


def draw_metric(x, y, value, label, accent=TEAL):
    width = 21.375
    height = 13.2

    rounded_box(
        x,
        y,
        width,
        height,
        face=WHITE,
        edge=BORDER,
        radius=1.0,
    )

    ax.add_patch(
        Rectangle(
            (x, y),
            width,
            0.75,
            facecolor=accent,
            edgecolor="none",
            zorder=2,
        )
    )

    put(
        x + 1.15,
        y + 1.65,
        value,
        size=12.0,
        color=NAVY,
        weight="bold",
    )

    put(
        x + 1.15,
        y + 6.35,
        label,
        size=5.25,
        color=MUTED,
        linespacing=1.12,
    )


def draw_flow_card(
    x,
    y,
    number,
    title,
    description,
    accent=TEAL,
):
    width = 16.4
    height = 8.2

    rounded_box(
        x,
        y,
        width,
        height,
        face=BLUE_LIGHT,
        edge=BORDER,
        radius=0.9,
    )

    put(
        x + 1.0,
        y + 0.85,
        number,
        size=5.0,
        color=accent,
        weight="bold",
    )

    put(
        x + 1.0,
        y + 2.25,
        title,
        size=5.8,
        color=NAVY,
        weight="bold",
    )

    put(
        x + 1.0,
        y + 4.75,
        description,
        size=4.85,
        color=MUTED,
        linespacing=1.1,
    )


def draw_time_card(
    x,
    y,
    period,
    purpose,
    count,
    accent,
):
    width = 28.6
    height = 8.3

    rounded_box(
        x,
        y,
        width,
        height,
        face=WHITE,
        edge=BORDER,
        radius=0.9,
    )

    put(
        x + 1.2,
        y + 1.1,
        period,
        size=6.0,
        color=accent,
        weight="bold",
    )

    put(
        x + 1.2,
        y + 3.35,
        purpose,
        size=5.1,
        color=INK,
    )

    put(
        x + 1.2,
        y + 5.65,
        count,
        size=5.0,
        color=MUTED,
    )


def draw_module_card(x, y, title, description):
    width = 44.0
    height = 7.25

    rounded_box(
        x,
        y,
        width,
        height,
        face=WHITE,
        edge=BORDER,
        radius=0.8,
    )

    # Small vertical accent
    ax.add_patch(
        Rectangle(
            (x, y + 0.8),
            0.55,
            height - 1.6,
            facecolor=TEAL,
            edgecolor="none",
            zorder=2,
        )
    )

    put(
        x + 1.45,
        y + 0.72,
        title,
        size=5.65,
        color=NAVY,
        weight="bold",
    )

    put(
        x + 1.45,
        y + 2.35,
        description,
        size=4.95,
        color=MUTED,
        linespacing=1.12,
    )

ax.add_patch(
    Rectangle(
        (0, 0),
        PAGE_WIDTH,
        21.7,
        facecolor=NAVY,
        edgecolor="none",
        zorder=0,
    )
)

ax.add_patch(
    Rectangle(
        (0, 0),
        PAGE_WIDTH,
        0.8,
        facecolor=TEAL,
        edgecolor="none",
        zorder=1,
    )
)

put(
    5.2,
    2.65,
    "PART II  |  SOLUTION DESIGN DOCUMENT",
    size=6.0,
    color="#A9D6D0",
    weight="bold",
)

put(
    5.2,
    5.0,
    "DYNAMIC EXPECTED-LOSS OPTIMIZATION\nIN CREDIT RISK",
    size=14.1,
    color=WHITE,
    weight="bold",
    linespacing=0.98,
)

put(
    5.2,
    11.6,
    "An Explainable & Fair Machine-Learning Framework",
    size=7.0,
    color="#D9E5EE",
)

put(
    5.2,
    14.7,
    (
        f"Version 1.0  |  {VERSION_DATE}  |  "
        f"Prepared by {AUTHOR}  |  "
        "Retrospective research prototype"
    ),
    size=5.2,
    color="#C5D3DE",
)

put(
    5.2,
    17.65,
    REPOSITORY,
    size=5.0,
    color="#8ED4C8",
    weight="bold",
    url=REPOSITORY,
)

rounded_box(
    5,
    23.0,
    90,
    10.5,
    face=PALE,
    edge=BORDER,
    radius=1.1,
)

ax.add_patch(
    Rectangle(
        (5, 24.0),
        0.8,
        8.3,
        facecolor=TEAL,
        edgecolor="none",
        zorder=2,
    )
)

put(
    7.0,
    24.0,
    "BUSINESS CASE",
    size=6.3,
    color=TEAL,
    weight="bold",
)

put(
    7.0,
    26.45,
    (
        "Converts historical charge-off risk estimates into a portfolio-selection rule. It combines calibrated risk,\n"
        "historical loss severity and funded amount, then tests whether the frozen rule selects a lower-loss subset\n"
        "while preserving cash-return performance and exposing stability, explanation and group-outcome risks."
    ),
    size=5.85,
    color=INK,
    linespacing=1.15,
)

metric_x = [5.0, 27.875, 50.75, 73.625]
metric_y = 35.0

draw_metric(
    metric_x[0],
    metric_y,
    "603,589",
    "resolved 36-month loans\nissued during 2011–2015",
    TEAL,
)

draw_metric(
    metric_x[1],
    metric_y,
    "5.00%",
    "2014 projected principal-loss\nconstraint; PD boundary 16.96%",
    GOLD,
)

draw_metric(
    metric_x[2],
    metric_y,
    "68.92%",
    "2015 loans retained; realized\nprincipal loss 5.27% vs 7.36%",
    TEAL,
)

draw_metric(
    metric_x[3],
    metric_y,
    "7.18%",
    "2015 undiscounted return on\nfunded amount vs 6.35% baseline",
    GOLD,
)

put(
    5.2,
    49.0,
    (
        "2015 OUT-OF-TIME MODEL AUC     "
        "LightGBM 0.6625   |   "
        "Logistic Regression 0.6569"
    ),
    size=5.35,
    color=MUTED,
    weight="bold",
)

section_heading(
    5.2,
    51.55,
    "HOW THE SOLUTION WORKS",
)

flow_y = 53.65

flow_x = [
    5.0,
    23.4,
    41.8,
    60.2,
    78.6,
]

flow_cards = [
    (
        "01",
        "LOAN DATA",
        "36-month Lending\nClub records",
    ),
    (
        "02",
        "PREPARE",
        "Resolved cohort;\nthree processed files",
    ),
    (
        "03",
        "MODEL",
        "Train, compare and\ncalibrate risk models",
    ),
    (
        "04",
        "EXPECTED LOSS",
        "Likelihood × severity\n× exposure",
    ),
    (
        "05",
        "GOVERN",
        "Test loss, return, drift,\nexplanations and groups",
    ),
]

for x, item in zip(flow_x, flow_cards):
    number, title, description = item

    draw_flow_card(
        x,
        flow_y,
        number,
        title,
        description,
    )

# Connect the five stages
for i in range(4):
    start_x = flow_x[i] + 16.55
    end_x = flow_x[i + 1] - 0.25

    ax.add_patch(
        FancyArrowPatch(
            (start_x, flow_y + 4.1),
            (end_x, flow_y + 4.1),
            arrowstyle="-|>",
            mutation_scale=6,
            linewidth=0.75,
            color=TEAL,
            zorder=3,
        )
    )

put(
    5.2,
    62.35,
    (
        "PD = charge-off probability   |   "
        "LGD = loss severity   |   "
        "EAD = exposure proxy   |   "
        "OOT = later-vintage test"
    ),
    size=4.9,
    color=MUTED,
)

section_heading(
    5.2,
    64.55,
    "CHRONOLOGICAL TEST DESIGN",
)

time_y = 66.55

draw_time_card(
    5.0,
    time_y,
    "2011–2013  |  TRAIN",
    "Model and preprocessing development",
    "157,993 loans",
    TEAL,
)

draw_time_card(
    35.7,
    time_y,
    "2014  |  VALIDATE & CALIBRATE",
    "Model checks, probability alignment and policy selection",
    "162,570 loans",
    GOLD,
)

draw_time_card(
    66.4,
    time_y,
    "2015  |  OUT-OF-TIME TEST",
    "Frozen model and policy evaluated on a later cohort",
    "283,026 loans",
    NAVY,
)

section_heading(
    5.2,
    76.1,
    "CODE AREAS  |  BUSINESS RESPONSIBILITIES",
)

left_x = 5.0
right_x = 51.0

row_y = [
    78.2,
    86.0,
    93.8,
    101.6,
]

draw_module_card(
    left_x,
    row_y[0],
    "01 / 01b  |  COHORT & OUTCOMES",
    (
        "Build the resolved cohort; keep application inputs separate\n"
        "from repayment, interest and recovery records."
    ),
)

draw_module_card(
    left_x,
    row_y[1],
    "02 / 03  |  DATA & FEATURES",
    (
        "Review quality and trends; prepare 21 baseline applicant\n"
        "features using rules fitted on 2011–13 training data only."
    ),
)

draw_module_card(
    left_x,
    row_y[2],
    "04  |  MODEL & PROBABILITIES",
    (
        "Compare Logistic Regression with LightGBM; recalibrate risk\n"
        "using 2014 data and save the frozen model. AUC: 0.6625 vs 0.6569."
    ),
)

draw_module_card(
    left_x,
    row_y[3],
    "04b / 04c  |  STABILITY & SENSITIVITY",
    (
        "Track shifts in inputs, scores and outcomes; separate borrower\n"
        "mix from within-group rate changes; test feature-policy variants."
    ),
)

draw_module_card(
    right_x,
    row_y[0],
    "05 / 05b  |  FINANCIAL DECISION",
    (
        "Use historical LGD (50.05%) and funded amount as EAD proxy;\n"
        "select the 2014 PD boundary; compare 2015 losses and returns."
    ),
)

draw_module_card(
    right_x,
    row_y[1],
    "06 / ADDITIONAL-FIGURES  |  EXPLAIN & AUDIT",
    (
        "Show feature contributions (TreeSHAP) and audit renter/non-renter\n"
        "outcomes. FPR ratio 1.8895 (1.4977 without home-ownership input)."
    ),
)

draw_module_card(
    right_x,
    row_y[2],
    "src/ + tests/  |  REUSABLE ENGINE",
    (
        "Reusable data, environment, feature, model and utility modules,\n"
        "plus project checks. requirements.txt records dependencies."
    ),
)

draw_module_card(
    right_x,
    row_y[3],
    "OUTPUTS & RUN  |  HAND-OFF",
    (
        "data/processed: cohort, loss and payment files; models/checkpoints:\n"
        "saved models/policy; reports: diagnostics, tables and figures.\n"
        "Run notebooks in order in Jupyter or VS Code; seed 42."
    ),
)

rounded_box(
    5.0,
    110.2,
    90.0,
    19.0,
    face=PALE,
    edge=BORDER,
    radius=1.0,
)

section_heading(
    6.2,
    111.35,
    "ASSUMPTIONS, LIMITATIONS & DEPLOYMENT BOUNDARY",
)

# Column divider
ax.plot(
    [50.0, 50.0],
    [115.0, 128.5],
    color=BORDER,
    linewidth=0.7,
    zorder=2,
)

put(
    6.2,
    114.5,
    "DATA & TIMING",
    size=5.7,
    color=TEAL,
    weight="bold",
)

put(
    6.2,
    116.55,
    (
        "• Originated loans with resolved outcomes only; rejected-applicant\n"
        "  repayment outcomes are unavailable.\n"
        "• Target is final-status charge-off, not fixed-horizon regulatory PD.\n"
        "• 36-month label maturity and resolved 2014 outcomes limit\n"
        "  point-in-time deployment realism.\n"
        "• Feature availability at the exact decision time is not verified\n"
        "  for every input field."
    ),
    size=4.9,
    color=INK,
    linespacing=1.12,
)

put(
    52.0,
    114.5,
    "FINANCIAL & GOVERNANCE",
    size=5.7,
    color=TEAL,
    weight="bold",
)

put(
    52.0,
    116.55,
    (
        "• Historical LGD (50.05%); original funded amount is an EAD proxy.\n"
        "• Return is undiscounted; funding, servicing, capital and time-value\n"
        "  costs are excluded.\n"
        "• Renter/non-renter is a proxy; SHAP is not causal or an approved\n"
        "  adverse-action reason code.\n"
        "• Retrospective research only; not production-ready."
    ),
    size=4.9,
    color=INK,
    linespacing=1.12,
)

put(
    5.2,
    130.45,
    (
        "TECHNOLOGY  Python 3.13.5  |  Pandas  |  NumPy  |  SciPy  |  "
        "scikit-learn 1.6.1  |  LightGBM  |  SHAP  |  Matplotlib"
    ),
    size=4.65,
    color=MUTED,
    weight="bold",
)

put(
    5.2,
    132.0,
    (
        "Fixed seed 42 supports repeatability; exact replication depends on "
        "the same source data and software environment."
    ),
    size=4.65,
    color=MUTED,
)

put(
    5.2,
    134.15,
    "DESIGN REVIEW / APPROVAL",
    size=4.9,
    color=NAVY,
    weight="bold",
)

put(
    54.0,
    134.15,
    "REVIEWER SIGNATURE / DATE",
    size=4.9,
    color=NAVY,
    weight="bold",
)

ax.plot(
    [5.2, 48.5],
    [138.3, 138.3],
    color=MUTED,
    linewidth=0.65,
)

ax.plot(
    [54.0, 95.0],
    [138.3, 138.3],
    color=MUTED,
    linewidth=0.65,
)

fig.savefig(
    SVG_FILE,
    format="svg",
    facecolor=WHITE,
    metadata={
        "Title": DOC_TITLE,
        "Creator": "Python / Matplotlib",
        "Description": (
            "One-page A4 Solution Design Document, Part II"
        ),
    },
)

plt.close(fig)

drawing = svg2rlg(str(SVG_FILE))

if drawing is None:
    raise RuntimeError(
        "Could not convert the SVG into a ReportLab drawing."
    )

# Fit the drawing to exact A4 dimensions.
scale_x = A4[0] / drawing.width
scale_y = A4[1] / drawing.height

drawing.scale(scale_x, scale_y)
drawing.width = A4[0]
drawing.height = A4[1]


class SVGPage(Flowable):
    """A full-page SVG drawing placed by ReportLab Platypus."""

    def __init__(self, report_drawing, width, height):
        super().__init__()

        self.report_drawing = report_drawing
        self.width = width
        self.height = height

        self.spaceBefore = 0
        self.spaceAfter = 0

    def wrap(self, available_width, available_height):
        return self.width, self.height

    def draw(self):
        renderPDF.draw(
            self.report_drawing,
            self.canv,
            0,
            0,
        )

document = BaseDocTemplate(
    str(PDF_FILE),
    pagesize=A4,
    leftMargin=0,
    rightMargin=0,
    topMargin=0,
    bottomMargin=0,
)

full_page_frame = Frame(
    0,
    0,
    A4[0],
    A4[1],
    leftPadding=0,
    rightPadding=0,
    topPadding=0,
    bottomPadding=0,
    id="full_page",
)

document.addPageTemplates([
    PageTemplate(
        id="A4_solution_design",
        frames=[full_page_frame],
    )
])

document.build([
    SVGPage(
        drawing,
        A4[0],
        A4[1],
    )
])

print("\nSolution Design Document generated successfully.")
print(f"SVG: {SVG_FILE}")
print(f"PDF: {PDF_FILE}")
