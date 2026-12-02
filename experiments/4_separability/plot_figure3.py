"""Figure 3 (Sec. 5.2): probe scores (logits) of the answer-convergent and answer-divergent GEOMLAMA en-sw questions,
from Word2Vec features and from Qwen2.5's last-layer hidden states (concatenated English and target-language
features). Each question is scored by the probe trained on the other folds (folds split by topic; one fold
assignment, seed 13).

    python experiments/4_separability/plot_figure3.py [--results_dir results] [--out results/separability/figure3.pdf]

Also writes a PNG and the plotted scores (.csv) next to the PDF. The submitted figure was drawn with scikit-learn
1.7.2, which assigns topics to folds differently (separability.py); with scikit-learn==1.7.2 installed, this script
redraws it exactly.
"""
import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from clc.config import MODEL_LABELS  # noqa: E402
from separability import SEED, features_path, load_features, oof_scores  # noqa: E402

CONV, DIV = "#4DBBD5", "#E64B35"  # answer-convergent / answer-divergent (CVD-safe pair)


def panel_scores(results_dir: str, representation: str, lang: str) -> tuple[np.ndarray, np.ndarray]:
    """(labels, out-of-fold scores) of the last layer of a representation (lexical features: their only layer)."""
    path = features_path(results_dir, representation, lang)
    if not path.exists():
        raise SystemExit(f"missing {path}: run extract_features.py / lexical_features.py first")
    y, concepts, layers = load_features(path)
    return y, oof_scores(layers[max(layers)], y, concepts, SEED)


def plot(panels: list[tuple[str, np.ndarray, np.ndarray]], path: Path) -> None:
    """One-column figure: score histograms of the two subsets, one panel per representation."""
    plt.rcParams.update({"font.family": "serif",
                         "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "TeX Gyre Termes", "DejaVu Serif"],
                         "mathtext.fontset": "stix", "pdf.fonttype": 42, "font.size": 8})
    fig, axes = plt.subplots(1, len(panels), figsize=(3.03, 1.42), sharey=True)
    for ax, (title, y, scores) in zip(axes, panels):
        edges = np.histogram_bin_edges(scores, bins=16)
        for label, color in ((0, CONV), (1, DIV)):
            ax.hist(scores[y == label], bins=edges, color=color, alpha=0.45, linewidth=0)
            ax.hist(scores[y == label], bins=edges, color=color, histtype="step", linewidth=1.0)
        ax.axvline(0, color="0.35", linestyle=(0, (3, 2)), linewidth=0.8)
        ax.set_title(title, fontsize=8, pad=2)
        ax.tick_params(labelsize=7, length=2, pad=1.5)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.set_xlabel("Probe score", fontsize=7.5, labelpad=1)
    axes[0].set_ylabel("Questions", fontsize=7.5, labelpad=2)
    handles = [plt.Rectangle((0, 0), 1, 1, facecolor=c, alpha=0.45, edgecolor=c, linewidth=1.0) for c in (CONV, DIV)]
    fig.legend(handles, ["Answer-convergent", "Answer-divergent"], loc="upper center", ncol=2, frameon=False,
               fontsize=7.5, bbox_to_anchor=(0.5, 1.07), handlelength=1.2, columnspacing=1.2, handletextpad=0.4)
    fig.subplots_adjust(left=0.12, right=0.99, bottom=0.24, top=0.80, wspace=0.12)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight", pad_inches=0.01)
    fig.savefig(path.with_suffix(".png"), dpi=300, bbox_inches="tight", pad_inches=0.01)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results_dir", default="results")
    parser.add_argument("--pair", default="sw", help="target language")
    parser.add_argument("--model", default="qwen", choices=sorted(MODEL_LABELS))
    parser.add_argument("--out", default=None, help="default: <results_dir>/separability/figure3.pdf")
    args = parser.parse_args()
    out = Path(args.out or Path(args.results_dir) / "separability" / "figure3.pdf")
    panels = [("Word2Vec", *panel_scores(args.results_dir, "word2vec", args.pair)),
              (f"{MODEL_LABELS[args.model]} (last layer)", *panel_scores(args.results_dir, args.model, args.pair))]
    plot(panels, out)
    with open(out.with_suffix(".csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["panel", "label", "score"])
        writer.writerows((title, int(a), repr(float(b))) for title, y, s in panels for a, b in zip(y, s))
    print(f"wrote {out}, {out.with_suffix('.png')}, {out.with_suffix('.csv')}")


if __name__ == "__main__":
    main()
