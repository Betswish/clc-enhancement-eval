"""Printing tables and drawing the grouped bar figures (Figures 1 and 2) from a results directory.

Runs     runs of any setting with items aligned to the base model's English items (missing runs: None), and the run
         each method is compared with (default or legacy mode)
signed, change, change_kept, show   table cells (changes with a † if their 95% paired bootstrap CI excludes 0)
draw_bars    the grouped bar figure of Figures 1 and 2 (needs matplotlib)
"""
from pathlib import Path

import numpy as np

from .bootstrap import paired_bootstrap_ci, paired_bootstrap_ci_kept, significant
from .config import compared_with, eval_dataset
from .scoring import load_result, load_run, result_dir

DAGGER = "†"


class Runs:
    """Runs of a results directory. Items are aligned to the English items of the base model on the evaluation
    dataset (results/<dataset>/<model>/base/en.json); a missing run is None. legacy: compare methods with the runs
    the submitted paper used (clc.config.compared_with)."""

    def __init__(self, results_dir: str | Path, legacy: bool = False):
        self.dir = results_dir
        self.legacy = legacy
        self.cache: dict = {}

    def ids(self, dataset: str, model: str) -> list[int] | None:
        """Items of the base model's English result on `dataset` (None if missing)."""
        key = ("ids", dataset, model)
        if key not in self.cache:
            path = result_dir(self.dir, dataset, model, "base") / "en.json"
            self.cache[key] = load_result(path).ids if path.exists() else None
        return self.cache[key]

    def get(self, setting: str, model: str, method: str, targets: list[str]) -> dict | None:
        """{x: (English result, x result)} of one run (clc.scoring.load_run), or None if a file is missing."""
        key = (setting, model, method, tuple(targets))
        if key not in self.cache:
            ids = self.ids(eval_dataset(setting), model)
            try:
                self.cache[key] = None if ids is None else load_run(self.dir, setting, model, method, list(targets),
                                                                    ids)
            except FileNotFoundError:
                self.cache[key] = None
        return self.cache[key]

    def compared_with(self, setting: str, method: str) -> tuple[str, str]:
        """(setting, method folder) of the un-intervened run that `method`'s results in `setting` are compared with."""
        return compared_with(method, setting, self.legacy)


# ---------------------------------------------------------------- table cells
def signed(value: float) -> str:
    """A change in points, e.g. +1.25 (a change that rounds to zero prints as +0.00)."""
    return f"{round(value, 2) + 0.0:+.2f}"


def change(deltas) -> str:
    """Mean of per-question changes (fractions) in points, with † if the 95% paired bootstrap CI excludes zero."""
    mean, lo, hi = paired_bootstrap_ci(deltas)
    return signed(100 * mean) + (DAGGER if significant(lo, hi) else "")


def change_kept(deltas, keep) -> str:
    """Like change, for the mean over language pairs of each pair's mean over its kept questions ([pairs, items])."""
    mean, lo, hi = paired_bootstrap_ci_kept(deltas, keep)
    return signed(100 * mean) + (DAGGER if significant(lo, hi) else "")


def show(rows: list[list[str]], left: int = 2) -> None:
    """Print rows as aligned columns (the first `left` columns left-aligned)."""
    widths = [max(len(r[k]) for r in rows if k < len(r)) for k in range(max(map(len, rows)))]
    for r in rows:
        print("  ".join(c.ljust(w) if k < left else c.rjust(w) for k, (c, w) in enumerate(zip(r, widths))))


# ---------------------------------------------------------------- grouped bar figures
# Nature-style (NPG) palette: cool hues for the inference-time methods, warm hues for the English-pivot methods, teal
# for DCO.
COLORS = {
    "+ INCLINE (FFN)": "#3C5488",
    "+ INCLINE (hidden)": "#4DBBD5",
    "+ RTV": "#8491B4",
    "+ MAPO": "#F39B7F",
    "+ LIDR": "#E64B35",
    "+ DCO": "#00A087",
}
METRICS = ["CLC", "Acc."]
TEXT_WIDTH_IN = 6.3  # printed width of the figures (full text width of the TACL template)


def _shade(color, amount=0.25):
    """Darken a color; amount = share of black."""
    import matplotlib.colors as mcolors

    r, g, b = mcolors.to_rgb(color)
    return r * (1 - amount), g * (1 - amount), b * (1 - amount)


def _fmt_delta(v: float) -> str:
    if abs(v) < 0.005:
        v = 0.0
    return f"{v:+.2f}".replace("-", "−")


def _short_title(setting: str) -> str:
    return setting.replace("Train on ", "").replace(", Test on ", " → ")


def _add_dots(ax, bars, bar_width, size, margin=1.0):
    """White dots for the accuracy bars (x, top, index in cluster): one column per bar, rows one bar width apart, with
    neighboring bars on alternating rows, so that neighboring dots sit at 45 degrees. Sizes in points. (Markers
    rather than a hatch: matplotlib's hatch density comes in steps of 6 per inch and is anchored to the page.)"""
    fig_w, fig_h = ax.figure.get_size_inches()
    (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
    pos = ax.get_position()
    pt_x = pos.width * fig_w * 72 / (x1 - x0)  # points per data unit
    pt = pos.height * fig_h * 72 / (y1 - y0)
    step, r, m = bar_width * pt_x / pt, size / 2 / pt, margin / pt  # row step = bar width, in y units
    xs, ys = [], []
    for x, top, j in bars:
        rows = [y0 + (k + 0.5) * step for k in range(j % 2, int((top - y0) / step) + 1, 2)]
        rows = [y for y in rows if y + r + m <= top]
        if not rows and top - y0 >= 2 * (r + m):  # bar too short for a row: one dot in its middle
            rows = [(y0 + top) / 2]
        xs += [x] * len(rows)
        ys += rows
    ax.scatter(xs, ys, s=size ** 2, marker="o", color="white", linewidths=0, zorder=4)


def draw_bars(data: dict, models: list[str], methods: list[str], out: str | Path, figsize, fonts: dict, ytick=10,
              bar_width=0.16, metric_gap=0.14, model_gap=0.42, pad=0.28, label_row_offset=2.5, headroom=0.32,
              subplots_adjust: dict | None = None, dot_size=1.25) -> None:
    """Grouped bar figure: one panel per setting; per model a CLC and an accuracy cluster of method bars around the
    baseline (dashed line). CLC bars are solid, accuracy bars dotted; each bar's change from the baseline is printed
    above its cluster and the baseline value under the cluster label. Saved as `out` (PDF) and as PNG next to it.

    data[setting][metric]["Baseline" | method] = per-model values (baseline absolute, methods as changes), with
    metric in METRICS. dot_size: diameter of the accuracy dots, in points as printed."""
    import matplotlib.pyplot as plt
    from matplotlib.legend_handler import HandlerPatch
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.ticker import MultipleLocator

    class HandlerDots(HandlerPatch):
        """Legend swatch with white dots, matching the accuracy bars."""

        def __init__(self, size, **kw):
            super().__init__(**kw)
            self.size = size

        def create_artists(self, legend, orig_handle, xdescent, ydescent, width, height, fontsize, trans):
            artists = super().create_artists(legend, orig_handle, xdescent, ydescent, width, height, fontsize, trans)
            dx = width / 4  # three dots of the diagonal pattern: two below, one above in between
            cx, cy = -xdescent + width / 2, -ydescent + height / 2
            dots = Line2D([cx - dx, cx + dx, cx], [cy - dx / 2, cy - dx / 2, cy + dx / 2], linestyle="none",
                          marker="o", markersize=self.size, markerfacecolor="white", markeredgewidth=0)
            dots.set_transform(trans)
            return artists + [dots]

    dot_size = dot_size * figsize[0] / TEXT_WIDTH_IN  # in figure points
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "TeX Gyre Termes", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })
    n = len(methods)
    cluster_w = n * bar_width
    offsets = (np.arange(n) - (n - 1) / 2) * bar_width
    pair = np.array([-1, 1]) * (cluster_w + metric_gap) / 2  # CLC / Acc. cluster centers within a model
    step = 2 * cluster_w + metric_gap + model_gap  # distance between model centers
    centers = np.arange(len(models)) * step
    half_line = cluster_w / 2 + 0.03  # half-width of the baseline dashed line
    x_min, x_max = centers[0] + pair[0] - cluster_w / 2 - pad, centers[-1] + pair[1] + cluster_w / 2 + pad

    fig, axes = plt.subplots(1, len(data), figsize=figsize)
    plt.subplots_adjust(**(subplots_adjust or {}))
    for ax_idx, (ax, setting) in enumerate(zip(np.atleast_1d(axes), data)):
        values, ticks, tick_labels, base_labels, acc_bars = [], [], [], [], []
        for mi in range(len(models)):
            for ki, metric in enumerate(METRICS):
                center = centers[mi] + pair[ki]
                base = data[setting][metric]["Baseline"][mi]
                deltas = [data[setting][metric][m][mi] for m in methods]
                tops = [base + d for d in deltas]
                values += [base] + tops
                ticks.append(center)
                tick_labels.append(metric)
                base_labels.append(base)
                ax.plot([center - half_line, center + half_line], [base, base], color="black",
                        linestyle=(0, (4, 2)), linewidth=1.3, zorder=10, solid_capstyle="butt")
                row = max([base] + tops)
                for j, (method, d, top) in enumerate(zip(methods, deltas, tops)):
                    c = COLORS[method]
                    ax.bar(center + offsets[j], top, width=bar_width, zorder=3, color=c, edgecolor=_shade(c),
                           linewidth=0.6, label=method if mi == 0 and ki == 0 else None)
                    if ki == 1:  # accuracy: same fill with white dots, added once the y-limits are known
                        acc_bars.append((center + offsets[j], top, j))
                    ax.annotate(_fmt_delta(d), xy=(center + offsets[j], row), xytext=(0, label_row_offset),
                                textcoords="offset points", ha="center", va="bottom", rotation=90,
                                fontsize=fonts["bar_label"], color="0.15", zorder=13)
        ax.set_xticks(ticks)
        ax.set_xticklabels(tick_labels, fontsize=fonts["tick"])
        ax.tick_params(axis="x", pad=1.5, length=0)
        ax.tick_params(axis="y", labelsize=fonts["tick"], pad=1.5)
        for t, b in zip(ticks, base_labels):  # baseline value under each cluster label
            ax.text(t, fonts["base_y"], f"({b:.2f})", transform=ax.get_xaxis_transform(), ha="center", va="top",
                    fontsize=fonts["baseline"], color="0.35", clip_on=False)
        for mi, model in enumerate(models):
            ax.text(centers[mi], fonts["model_y"], model, transform=ax.get_xaxis_transform(), ha="center",
                    va="top", fontsize=fonts["model"], fontweight="bold", clip_on=False)
        for mi in range(len(models) - 1):
            ax.axvline((centers[mi] + centers[mi + 1]) / 2, color="0.86", linewidth=0.75, zorder=1)
        lo, hi = min(values), max(values)
        ax.set_ylim(max(0, lo - max(2.5, 0.08 * (hi - lo))), hi + max(10.0, headroom * (hi - lo)))
        ax.set_xlim(x_min, x_max)
        _add_dots(ax, acc_bars, bar_width, dot_size)
        ax.set_title(_short_title(setting), fontsize=fonts["title"], pad=fonts.get("title_pad", 4))
        if ax_idx == 0:
            ax.set_ylabel("Score", fontsize=fonts["label"], labelpad=4)
        ax.grid(axis="y", linestyle=":", linewidth=0.55, alpha=0.62, zorder=0)
        ax.set_axisbelow(True)
        ax.yaxis.set_major_locator(MultipleLocator(ytick))
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)

    handles = [Line2D([0], [0], color="black", linestyle=(0, (4, 2)), linewidth=1.3)]
    labels = ["Baseline"]
    for m in methods:
        handles.append(Patch(facecolor=COLORS[m], edgecolor=_shade(COLORS[m]), linewidth=0.6))
        labels.append(m)
    # one swatch per metric, so that solid vs. dotted reads at a glance
    acc_handle = Patch(facecolor="0.35", edgecolor="0.2", linewidth=0.6)
    handles += [Patch(facecolor="0.35", edgecolor="0.2", linewidth=0.6), acc_handle]
    labels += ["CLC", "Accuracy"]
    fig.legend(handles, labels, loc="upper center", ncol=len(labels), frameon=False,
               handler_map={acc_handle: HandlerDots(dot_size)},
               bbox_to_anchor=(0.5, fonts.get("legend_y", 1.0)), fontsize=fonts["legend"], handlelength=1.6,
               columnspacing=1.0, handletextpad=0.4)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(out.with_suffix(".png"), dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
