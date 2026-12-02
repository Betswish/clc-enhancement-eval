"""Figure 2 (Sec. 5.1): GEOMLAMA CLC and accuracy of methods trained or fitted on BMLAMA, MMMLU or XCSQA.

The values are those of tables.py (table 2): the baseline is the base model (absolute), each bar the baseline plus the
method's change against the un-intervened model scored the same way (inference-time methods: the base model under
their own scorer), rounded to the two decimals printed in the figure. The script prints the values it draws.

    python experiments/3_geomlama/figure2.py [--results_dir results] [--out figures/2_geomlama-cross.pdf]
"""
import argparse

from clc.config import MODEL_LABELS
from clc.report import Runs, draw_bars
from tables import LABELS, METHODS, MODELS, SOURCES, figure2_values

LAYOUT = dict(  # as in the paper
    figsize=(13.2, 3.55),
    fonts=dict(title=14.5, label=18.5, tick=10.5, legend=12, bar_label=6.6, baseline=8.0, model=13.8,
               base_y=-0.07, model_y=-0.15, legend_y=1.04, title_pad=6),
    subplots_adjust=dict(left=0.05, right=0.995, top=0.82, bottom=0.22, wspace=0.08),
)


def figure2_data(res: Runs) -> dict:
    """data[setting][metric]["Baseline" | bar] = per-model values, as drawn (raises if a run is missing)."""
    values = figure2_values(res)
    missing = [(src, model, k) for (src, model), row in values.items() for k, v in row.items() if v is None]
    if missing:
        raise SystemExit(f"missing results (source, model, method): {missing}")
    data = {}
    for src, name in SOURCES.items():
        panel = {"CLC": {}, "Acc.": {}}
        for key in ["Baseline", *METHODS]:
            bar = key if key == "Baseline" else "+ " + LABELS[key]
            for k, metric in enumerate(panel):
                panel[metric][bar] = [round(values[src, model][key][k], 2) for model in MODELS]
        data[f"Train on {name}, Test on GEOMLAMA"] = panel
    return data


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results_dir", default="results")
    p.add_argument("--out", default="figures/2_geomlama-cross.pdf", help="PDF path (a PNG is written next to it)")
    args = p.parse_args()
    data = figure2_data(Runs(args.results_dir))
    for setting, panel in data.items():
        print(setting)
        for metric, bars in panel.items():
            for bar, values in bars.items():
                print(f"  {metric:<5} {bar:<19}" + " / ".join(f"{v:+.2f}" if bar != "Baseline" else f"{v:.2f}"
                                                            for v in values))
    draw_bars(data, [MODEL_LABELS[m] for m in MODELS], ["+ " + LABELS[m] for m in METHODS], args.out, **LAYOUT)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
