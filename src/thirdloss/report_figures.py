"""Analytic method diagrams and publication figures from the explorer's raw-run snapshot."""

import os
import textwrap
from pathlib import Path
from statistics import median
from tempfile import NamedTemporaryFile

import numpy as np
from matplotlib.animation import PillowWriter
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.image import imread
from matplotlib.patches import FancyBboxPatch, Rectangle

from .readme_comparisons import PRIMARY, SHORT, STAGES as STAGE_TITLES, highlights, paired_runs
from .records import HORIZONS, PAGES
from .report_records import COLORS, METHODS, REPOSITORY, STAGES, finite

INK = "#263735"
GRID = "#dbe2df"
# Shape and color both encode the evidence state, so the meaning survives grayscale or color-vision deficiency.
GLYPHS = {"positive": ("✓", "#1a7f37"), "negative": ("✗", "#b42318"),
          "pending": ("…", "#9a6700"), "descriptive": ("–", "#57606a")}


def _save(figure: Figure, path: Path, dpi: int = 170, tight: bool = True) -> None:
    """Write a stable PNG atomically for Pages and the ReportLab paper."""
    FigureCanvasAgg(figure)
    with NamedTemporaryFile(dir=path.parent, suffix=".png", delete=False) as handle:
        temp = Path(handle.name)
    try:
        figure.savefig(temp, format="png", dpi=dpi, bbox_inches="tight" if tight else None, facecolor="white")
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)
        figure.clear()


def architecture(path: Path) -> None:
    """Draw the mathematical computation graph and the trainable coordinate choice."""
    fig = Figure(figsize=(10.2, 3.2))
    ax = fig.subplots()
    ax.set(xlim=(0, 10), ylim=(0, 3.25))
    ax.axis("off")

    def box(x, y, w, h, line1, line2, fill):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.1",
                                   facecolor=fill, edgecolor="#afc7c0", linewidth=1.1))
        ax.text(x + w / 2, y + h * 0.63, line1, ha="center", va="center",
                color=INK, fontsize=9.6, fontweight="bold")
        ax.text(x + w / 2, y + h * 0.29, line2, ha="center", va="center", color=INK, fontsize=8.5)

    def arrow(start, end):
        ax.annotate("", xy=end, xytext=start, arrowprops={"arrowstyle": "-|>", "color": "#506c65",
                    "lw": 1.25, "shrinkA": 1, "shrinkB": 2})

    box(0.06, 2.12, 2.01, 0.77, "TinyStories", "all decoder weights", "#e7f2ef")
    box(0.06, 0.42, 2.01, 0.77, "Research abstracts", "Pythia QKV adapters", "#e7f2ef")
    box(2.65, 1.27, 1.85, 0.77, "Training windows", "next-token targets", "#f0f3f1")
    box(5.15, 2.12, 2.0, 0.77, "Two-window Hessian", "independent signs u, v", "#f6ede6")
    box(7.84, 2.12, 2.0, 0.77, "Third derivative", "r = grad(uᵀ H v)", "#e7f2ef")
    box(7.84, 0.42, 2.0, 0.77, "Training objective", "CE + (gate/p) λ‖r‖²", "#d9eee8")
    arrow((2.08, 2.48), (2.65, 1.83))
    arrow((2.08, 0.80), (2.65, 1.47))
    arrow((4.51, 1.84), (5.14, 2.47))
    arrow((7.17, 2.5), (7.82, 2.5))
    arrow((8.84, 2.08), (8.84, 1.2))
    arrow((4.51, 1.43), (7.80, 0.73))
    ax.text(6.12, 1.27, "full-batch CE", fontsize=8, color="#526863", ha="center")
    ax.text(4.95, 0.23, "Autograd computes both gradients. AdamW uses their clipped sum.",
            fontsize=8, color="#526863", ha="center")
    _save(fig, path)


def _axes_style(ax, xlabel, ylabel):
    """Give each scale its units and never imply a zero baseline for a difference plot."""
    ax.set_xlabel(xlabel, fontsize=9)
    ax.set_ylabel(ylabel, fontsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#91a09c")
    ax.tick_params(labelsize=8, color="#91a09c")


def penalty_directions(path: Path) -> None:
    """Illustrate local penalty gradients on known losses, independently of training data."""
    w = np.linspace(-0.75, 0.75, 301)
    # Integrate L'' = 2 sqrt(1+w) twice, fixing the loss and its slope at zero at the origin.
    asymmetric = (8 / 15) * ((1 + w)**2.5 - 1) - (4 / 3) * w
    examples = (
        ("Asymmetric minimum\n" + r"$L''=2\sqrt{1+w}$", (asymmetric, 2 * np.sqrt(1 + w), 1 / (1 + w))),
        ("Flat quartic\n" + r"$L=w^4$", (w**4, 12 * w**2, (24 * w)**2)),
        ("Steep quadratic\n" + r"$L=100w^2$", (100 * w**2, np.full_like(w, 200), np.zeros_like(w))),
    )
    labels = ("Ordinary loss $L$", "Hessian trace $L''$", "Third-derivative penalty $[L''']^2$")
    colors = (COLORS["ce"], COLORS["trace"], COLORS["third"])
    fig = Figure(figsize=(10.2, 5.9), layout="constrained")
    axes = fig.subplots(3, 3, sharex=True)
    for column, (title, curves) in enumerate(examples):
        axes[0, column].set_title(title, fontsize=13, color=INK)
        for row, values in enumerate(curves):
            ax = axes[row, column]
            _axes_style(ax, "Weight $w$" if row == 2 else "", labels[row] if column == 0 else "")
            ax.locator_params(axis="y", nbins=4)
            ax.set_xticks([-.5, 0, .5])
            ax.axvline(0, color="#9eaaa5", lw=.85, linestyle=":")
            ax.plot(w, values, lw=2.2, color=colors[row])
            ax.plot(0, np.interp(0, w, values), "o", ms=5, mfc="white", mec=colors[row], mew=1.5)

            # Arrows indicate the algebraic descent direction. Their length is for legibility.
            if row and column == 0:
                steps = [(0, -.23 if row == 1 else .23)]
            elif row and column == 1:
                steps = [(-.55, -.32), (.55, .32)]
            else:
                steps = []
            for start, end in steps:
                y_start, y_end = np.interp([start, end], w, values)
                ax.annotate("", (end, y_end), (start, y_start),
                            arrowprops={"arrowstyle": "-|>", "mutation_scale": 17,
                                        "lw": 2.2, "color": colors[row], "shrinkA": 3, "shrinkB": 0})
    # Common zero references make constant positive curvature and a zero penalty easy to read.
    axes[1, 2].set(ylim=(-12, 232), yticks=[0, 100, 200])
    axes[2, 2].set(ylim=(-.12, 1.05), yticks=[0, .5, 1])
    _save(fig, path)


def _curves(study, path) -> bool:
    """Draw actual development measurements in stage/phase panels, preserving run identity."""
    groups = {}
    for run in study["runs"]:
        points = [(e["tokens"], e["dev_nll"]) for e in run["events"]
                  if finite(e.get("tokens")) and finite(e.get("dev_nll"))]
        if points:
            groups.setdefault((run.get("stage"), run.get("phase")), []).append((run, points))
    if not groups:
        return False
    columns = min(2,len(groups))
    rows = (len(groups)+columns-1)//columns
    fig = Figure(figsize=(4.8*columns, 2.65*rows), layout="constrained")
    axes = fig.subplots(rows, columns, squeeze=False).ravel()
    for unused in axes[len(groups):]:
        unused.set_visible(False)
    for ax, ((stage, phase), series) in zip(axes, groups.items()):
        labels = set()
        for run, points in series:
            method = run.get("method")
            label = METHODS.get(method, method) if method not in labels else "_nolegend_"
            labels.add(method)
            tokens, losses = zip(*points)
            ax.plot(tokens, losses, color=COLORS.get(method, "#777"), marker=".",
                    markersize=3, linewidth=1, alpha=0.78, label=label)
        _axes_style(ax, "Training target tokens", "Fixed-window dev NLL (nats/token)")
        ax.set_title(f"{STAGES.get(stage, stage)}  /  {phase}", loc="left", fontsize=11, color=INK)
        ax.legend(loc="best", fontsize=7, frameon=False, ncol=2)
    _save(fig, path)
    return True


def _paired(study, path) -> bool:
    """Show every seed and the median interval for each registered comparison."""
    rows = [(stage, baseline, stats) for stage, outcome in study["stages"].items()
            for baseline, stats in outcome.get("comparisons", {}).items() if stats.get("pairs")]
    if not rows:
        return False
    fig = Figure(figsize=(8.5, 1.5 + 0.72 * len(rows)), layout="constrained")
    ax = fig.subplots()
    axis_labels = []
    for index, (stage, baseline, stats) in enumerate(rows):
        axis_labels.append(f"{STAGES[stage]} / {METHODS[baseline]}")
        pairs = stats["pairs"]
        y = [index + (k - (len(pairs) - 1) / 2) * 0.036 for k in range(len(pairs))]
        ax.scatter([pair["delta"] for pair in pairs], y, color=COLORS["third"], s=21, zorder=2)
        lo, hi = stats["median_ci"]
        if finite(lo) and finite(hi):
            ax.hlines(index + 0.22, lo, hi, color=INK, linewidth=1.5)
        ax.scatter([stats["median_delta"]], [index + 0.22], color=INK, marker="D", s=25, zorder=3)
    ax.axvline(0, color="#677572", linewidth=0.8, linestyle="--")
    ax.set_yticks(range(len(rows)), axis_labels)
    _axes_style(ax, "Test NLL difference, third-order minus baseline (nats/token)", "")
    ax.set_title("Paired seed differences and marginal median intervals", loc="left", fontsize=11, color=INK)
    _save(fig, path)
    return True


def _hybrid_width(study,path):
    """Plot observed, identifiable widths for each seed in its own panel on a shared scale."""
    groups = {}
    for r in study["runs"]:
        points = [(p["tokens"]/1e6,p["width"]) for p in r.get("widths",{}).values() if finite(p["width"])]
        if points:
            groups.setdefault(r["seed"],[]).append((r["method"],sorted(points)))
    if not groups:
        return False
    columns = min(2,len(groups))
    rows = (len(groups)+columns-1)//columns
    fig = Figure(figsize=(8,2.7*rows+0.6),layout="constrained")
    axes = fig.subplots(rows,columns,sharey=True,squeeze=False).ravel()
    for ax,(seed,records) in zip(axes,sorted(groups.items())):
        for arm,points in records:
            x,y = zip(*points)
            ax.plot(x,y,marker="o",ms=3,color=COLORS[arm],label=METHODS[arm],alpha=.85)
        ax.set_title(f"TinyStories · seed {seed}",loc="left",fontsize=10)
        _axes_style(ax,"Training targets (millions)","Directional width")
        ax.legend(frameon=False,fontsize=6,ncol=2)
    for ax in axes[len(groups):]:
        ax.set_visible(False)
    _save(fig,path)
    return True


def _dev_gap(study, path) -> bool:
    """Animate each matched seed's third-order minus baseline development NLL as training proceeds.

    The values are the fixed-window development checkpoints the trainer recorded, so this is a post hoc,
    descriptive view and not the registered test. Frames are written with Matplotlib's documented
    MovieWriter protocol: https://matplotlib.org/stable/api/_as_gen/matplotlib.animation.PillowWriter.html
    """
    panels = []
    for stage in STAGES:
        series = {"ce": [], "trace": []}
        for pair in paired_runs(study, stage, "confirm", PRIMARY):
            curves = {m: {e["tokens"]: e["dev_nll"] for e in pair[m].get("events", [])
                          if finite(e.get("tokens")) and finite(e.get("dev_nll"))} for m in PRIMARY}
            shared = sorted(set.intersection(*(set(c) for c in curves.values())))
            if len(shared) > 1:
                for baseline in series:
                    series[baseline].append({t: curves["third"][t] - curves[baseline][t] for t in shared})
        if series["ce"]:
            panels.append((stage, series))
    if not panels:
        return False
    fig = Figure(figsize=(9, 2.45 * len(panels) + 1.0), layout="constrained")
    axes = fig.subplots(len(panels), 2, squeeze=False)
    updates = []
    for row, (stage, series) in zip(axes, panels):
        budget = HORIZONS[stage]
        for ax, (baseline, seeds) in zip(row, series.items()):
            values = [v for gaps in seeds for v in gaps.values()]
            low, high = min(min(values), 0.), max(max(values), 0.)
            pad = 0.08 * (high - low or 1e-6)
            # Fixed limits across frames: rescaling during the animation would exaggerate late differences.
            ax.set(xlim=(0, budget / 1e6), ylim=(low - pad, high + pad))
            ax.axhline(0, color="#677572", linewidth=0.8, linestyle="--")
            _axes_style(ax, "Training targets (millions)", "Δ dev NLL (nats/token)")
            ax.set_title(f"{STAGE_TITLES[stage]} · third order − {METHODS[baseline]}", loc="left", fontsize=9, color=INK)
            thin = [ax.plot([], [], color=COLORS[baseline], alpha=0.45, linewidth=1)[0] for _ in seeds]
            common = sorted(set.intersection(*(set(gaps) for gaps in seeds)))
            middle = {t: median(gaps[t] for gaps in seeds) for t in common}
            bold = ax.plot([], [], color=INK, linewidth=2.2, label=f"median of {len(seeds)} seeds")[0]
            label = ax.text(0.99, 0.95, "", transform=ax.transAxes, ha="right", va="top", fontsize=8, color=INK)
            ax.legend(loc="lower right", fontsize=7, frameon=False)
            updates.append((budget, seeds, thin, middle, bold, label))
    note = fig.suptitle("", fontsize=10, color=INK)

    def draw(progress):
        for budget, seeds, thin, middle, bold, label in updates:
            cutoff = progress * budget
            for line, gaps in zip(thin, seeds):
                shown = [t for t in gaps if t <= cutoff]
                line.set_data([t / 1e6 for t in shown], [gaps[t] for t in shown])
            shown = [t for t in middle if t <= cutoff]
            bold.set_data([t / 1e6 for t in shown], [middle[t] for t in shown])
            label.set_text(f"median Δ = {middle[shown[-1]]:+.6f}" if shown else "")
        note.set_text(f"Paired development-loss gap · {progress:.0%} of training · below 0 favors third order\n"
                      "Post hoc and descriptive: recorded fixed-window development checkpoints, not the registered test")

    FigureCanvasAgg(fig)
    writer = PillowWriter(fps=5)
    with NamedTemporaryFile(dir=path.parent, suffix=".gif", delete=False) as handle:
        temp = Path(handle.name)
    try:
        with writer.saving(fig, str(temp), dpi=90):
            # Reveal the curves over 36 frames, then hold the final state for two seconds.
            for progress in [*np.linspace(1 / 36, 1, 36), *[1.0] * 10]:
                draw(float(progress))
                writer.grab_frame()
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)
    return True


def _text_block(fig, x, y, text, width, size, **style):
    """Place wrapped text in figure coordinates and return the height it used."""
    # Wrap each explicit line separately so command listings keep their line breaks.
    lines = [line for part in text.split("\n") for line in (textwrap.wrap(part, width) or [""])]
    fig.text(x, y, "\n".join(lines), ha="left", va="top", fontsize=size, color=style.pop("color", INK),
             linespacing=1.35, **style)
    return len(lines) * size * 1.35 / (fig.get_figheight() * 72)


def _picture(fig, path, rect):
    """Embed an existing figure without redrawing it, preserving its aspect ratio at the top of the slot."""
    ax = fig.add_axes(rect)
    ax.imshow(imread(path))
    ax.set_anchor("N")
    ax.axis("off")


def _facts(fig, facts, x, y, width, size, *, detailed=False):
    """List findings with a colored state glyph, optionally with a bold title, and return the height used."""
    used, indent, gap = 0., 0.36 / fig.get_figwidth(), size * 0.6 / (fig.get_figheight() * 72)
    for fact in facts:
        glyph, color = GLYPHS[fact.status]
        fig.text(x, y - used, glyph, ha="left", va="top", fontsize=size + 1, color=color, fontweight="bold")
        if detailed:
            used += _text_block(fig, x + indent, y - used, fact.title, width, size, fontweight="bold")
        used += _text_block(fig, x + indent, y - used, fact.text if detailed else fact.short, width, size) + gap
    return used


def summary_card(study, path: Path, directory: Path) -> None:
    """Draw the whole study as one 16:9 image for a social-media post: question, method and findings."""
    fig = Figure(figsize=(9.6, 5.4))
    fig.text(0.03, 0.95, "Does penalizing how fast loss curvature changes help language models?", fontsize=15.5,
             fontweight="bold", color=INK, va="top")
    fig.text(0.03, 0.875, "Preregistered test of a third-derivative training penalty on a TinyStories decoder (pretraining) "
             "and Pythia-410M LoRA adapters (fine-tuning)", fontsize=8.6, color="#526863", va="top")
    fig.text(0.03, 0.80, "Method", fontsize=10, fontweight="bold", color=INK, va="top")
    _picture(fig, directory / "architecture.png", (0.02, 0.49, 0.48, 0.29))
    _text_block(fig, 0.03, 0.475, "Objective = cross-entropy + λ‖∇θ(uᵀHv)‖² with random sign vectors u, v: an unbiased "
                "estimate of the squared third derivative of the next-token loss with respect to the weights.", 78, 7.6)
    if (directory / "paired.png").is_file() and study["runs"]:
        _picture(fig, directory / "paired.png", (0.03, 0.09, 0.46, 0.27))
    fig.text(0.53, 0.80, f"Findings · snapshot {study.get('generated_at', '')[:10]}", fontsize=10, fontweight="bold",
             color=INK, va="top")
    facts = [f for f in highlights(study) if f.card]
    if facts:
        _facts(fig, facts, 0.53, 0.74, 56, 8.2)
    else:
        _text_block(fig, 0.53, 0.74, "Results pending. The protocol, code and run matrix are public.", 56, 9)
    legend = "   ".join(f"{GLYPHS[k][0]} {v}" for k, v in (("positive", "supported"), ("negative", "not supported or a cost"),
                                                          ("pending", "pending"), ("descriptive", "descriptive")))
    fig.text(0.53, 0.115, legend, fontsize=7, color="#526863")
    fig.add_artist(Rectangle((0, 0), 1, 0.07, transform=fig.transFigure, color="#e7f2ef", zorder=-1))
    fig.text(0.03, 0.035, f"Code, data, models and paper: {REPOSITORY.removeprefix('https://')}", fontsize=6.3,
             color=INK, va="center")
    _save(fig, path, dpi=170, tight=False)


POSTER_TEXT = {
    "question": "Flat-minimum theory links fits that tolerate weight changes to better generalization (Hochreiter and "
                "Schmidhuber, 1997). Earlier language-model work penalized the Hessian trace, the average curvature of the "
                "loss. Curvature can be small at a minimum yet grow quickly nearby. Does also penalizing how fast curvature "
                "changes, the third derivative of the next-token loss with respect to the weights, improve prediction of "
                "held-out text?",
    "method": "Objective: cross-entropy + λ‖∇θ(uᵀHv)‖² with independent random sign vectors u and v. Its expectation is the "
              "squared Frobenius norm of the minibatch third-derivative tensor, mixed partials included. Autograd differentiates "
              "it again, so each update carries a fourth-order term. Baselines: plain AdamW and a Hessian-trace penalty. "
              "Controls: randomized gradient signs, squared Hessian norm, trace + third, unigram and the initial checkpoint. "
              "Models: a TinyStories decoder trained from scratch (all weights) and Pythia-410M with LoRA adapters.",
    "protocol": "Preregistered before any result. Penalty strengths are selected on development data. Paired seeds share "
                "initialization and data order across methods. Primary metric: test NLL at equal training tokens. Decision: "
                "one-sided paired sign tests against both baselines with Holm correction. Test sets stay frozen until the "
                "comparisons are sealed. A TinyStories follow-up compares late, curvature-dependent and replayed "
                "third-derivative schedules by directional width.",
    "limits": "Small models, short budgets and one hardware platform. Width and curvature depend on the weight coordinates "
              "(Dinh et al., 2017), so flatness is compared only within a model. The derivative penalty multiplies training cost.",
}


def conclusion(study) -> str:
    """Put each stage's registered test decision into words; the Results panel carries the numbers."""
    # Interpretations come from analysis.analyze_stage: improved needs Holm p ≤ 0.05, adverse a median interval above zero.
    phrases = {"improved": "significantly better than", "inconclusive": "not significantly better than", "adverse": "worse than"}
    lines = []
    for stage, name in STAGE_TITLES.items():
        outcome = study["stages"].get(stage, {})
        if not outcome.get("complete"):
            lines.append(f"{name}: the registered test is still pending.")
            continue
        groups = {}
        for baseline, stats in outcome["comparisons"].items():
            groups.setdefault(stats["interpretation"], []).append(SHORT[baseline])
        parts = [f"{phrases[k]} {' and '.join(groups[k])}" for k in phrases if k in groups]
        verdict = "supports" if outcome.get("status") == "confirmed" else "does not support"
        lines.append(f"{name}: third order was {', and '.join(parts)} on test NLL. This {verdict} the preregistered hypothesis.")
    return "\n".join(lines)


def poster(study, path: Path, directory: Path, products: dict) -> None:
    """Lay out the paper as a landscape conference poster from the published figures and generated findings."""
    fig = Figure(figsize=(20, 12.5))
    fig.add_artist(Rectangle((0, 0.885), 1, 0.115, transform=fig.transFigure, color="#e7f2ef", zorder=-1))
    fig.text(0.02, 0.975, "Penalizing third derivatives of the loss in language-model training", fontsize=32,
             fontweight="bold", color=INK, va="top")
    fig.text(0.02, 0.918, f"Libor “Burny” Burian · Hypercurious Lab · results snapshot {study.get('generated_at', '')[:10]}",
             fontsize=15, color=INK, va="top")
    fig.text(0.98, 0.918, f"Interactive results: {PAGES.removeprefix('https://')}", fontsize=10, color="#526863",
             va="top", ha="right")

    def section(x, y, title):
        fig.text(x, y, title, fontsize=17, fontweight="bold", color="#006b5f", va="top")
        return y - 0.035

    facts = highlights(study)
    left, middle, right = 0.02, 0.35, 0.68
    y = section(left, 0.86, "1 · Question")
    y -= _text_block(fig, left, y, POSTER_TEXT["question"], 72, 11.5) + 0.02
    y = section(left, y, "2 · Method")
    _picture(fig, directory / "architecture.png", (left, y - 0.16, 0.3, 0.16))
    y -= 0.175
    y -= _text_block(fig, left, y, POSTER_TEXT["method"], 72, 11.5) + 0.02
    if "paired" in products:
        y = section(left, y, "Paired test differences")
        _picture(fig, directory / products["paired"], (left, y - 0.12, 0.3, 0.12))
        y -= 0.135
    y = section(left, y, "Conclusion")
    _text_block(fig, left, y, conclusion(study), 72, 11.5)
    y = section(middle, 0.86, "3 · Why third derivatives? Analytic examples")
    _picture(fig, directory / "penalty-directions.png", (middle, y - 0.29, 0.3, 0.29))
    y -= 0.30
    y -= _text_block(fig, middle, y, "Circles mark the ordinary minima; arrows show each penalty's descent direction. "
                     "A steep quadratic has constant curvature and zero third-derivative penalty; at the flat quartic both "
                     "penalties pull displaced weights back.", 76, 10.5, color="#526863") + 0.02
    y = section(middle, y, "4 · Protocol")
    y -= _text_block(fig, middle, y, POSTER_TEXT["protocol"], 72, 11.5) + 0.02
    y = section(middle, y, "5 · Limitations")
    pending = " Some registered comparisons were still pending at this snapshot." if any(f.status == "pending" for f in facts) else ""
    y -= _text_block(fig, middle, y, POSTER_TEXT["limits"] + pending, 72, 11.5) + 0.02
    y = section(middle, y, "Reproduce")
    _text_block(fig, middle, y, "uv sync --locked\nuv run --locked thirdloss verify\n"
                "uv run --locked thirdloss study --with-hybrid --with-flatness\nuv run --locked thirdloss report",
                200, 10.5, family="monospace")
    y = section(right, 0.86, "6 · Results")
    if facts:
        _facts(fig, facts, right, y, 70, 10.2, detailed=True)
    else:
        _text_block(fig, right, y, "Results pending. The protocol, code and run matrix are public.", 70, 12)
    _save(fig, path, dpi=100, tight=False)


def build_figures(study: dict, directory: Path) -> dict:
    """Always emit the method illustrations and add measured plots when observations exist."""
    directory.mkdir(parents=True, exist_ok=True)
    architecture(directory / "architecture.png")
    penalty_directions(directory / "penalty-directions.png")
    products = {"architecture": "architecture.png", "penalty_directions": "penalty-directions.png"}
    for key, name, draw in (("curves", "curves.png", _curves), ("paired", "paired.png", _paired),
                            ("hybrid_width", "hybrid_width.png", _hybrid_width), ("dev_gap", "dev-gap.gif", _dev_gap)):
        file = directory / name
        if draw(study, file):
            products[key] = file.name
        else:
            file.unlink(missing_ok=True)
    # The shareable summaries reuse the figures above and the README's generated findings.
    summary_card(study, directory / "summary-card.png", directory)
    poster(study, directory / "poster.png", directory, products)
    products.update(summary_card="summary-card.png", poster="poster.png")
    return products
