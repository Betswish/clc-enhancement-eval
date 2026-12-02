"""Figure 1 (Sec. 4.2): average CLC and accuracy on MMMLU of methods trained or fitted on BMLAMA or XCSQA.

The values are the Avg. columns of Table 21 (tables.py): the baseline is the base model (absolute), each bar the
baseline plus the method's change against the un-intervened model scored the same way (INCLINE (hidden) and RTV:
the base model under their Hugging Face scorer; INCLINE (FFN): its sigma-0 run, or with --legacy the base model, as
the submitted paper), rounded to the two decimals printed in the figure. The script prints the values it draws.

    python experiments/2_cross_domain/figure1.py [--results_dir results] [--out figures/1_cross_domain.pdf] [--legacy]
"""
import argparse

from clc.config import MODEL_LABELS
from clc.report import Runs, draw_bars
from tables import MODELS, SOURCES, TARGETS, language_values

BARS = {"incline_ffn_bi": "+ INCLINE (FFN)", "incline_hidden_bi": "+ INCLINE (hidden)", "rtv_joint": "+ RTV",
        "mapo_bi": "+ MAPO", "lidr_bi": "+ LIDR", "dco_bi": "+ DCO"}
LAYOUT = dict(  # as in the paper
    figsize=(10.2, 3.0),
    fonts=dict(title=11, label=12, tick=10, legend=9, bar_label=6.6, baseline=7.2, model=9.6,
               base_y=-0.088, model_y=-0.19, legend_y=1.02),
    subplots_adjust=dict(left=0.055, right=0.995, top=0.80, bottom=0.25, wspace=0.10),
)


def figure1_data(res: Runs) -> dict:
    """data[setting][metric]["Baseline" | bar] = per-model values, as drawn (raises if a run is missing)."""
    data = {}
    for src in TARGETS:
        panel = {"CLC": {}, "Acc.": {}}
        for method, bar in [("base", "Baseline")] + list(BARS.items()):
            values = [language_values(res, src, model, method) for model in MODELS]
            missing = [m for m, v in zip(MODELS, values) if v is None]
            if missing:
                raise SystemExit(f"missing results: {src} -> MMMLU, {method}, models {missing}")
            panel["CLC"][bar] = [round(v["Avg."][1], 2) for v in values]
            panel["Acc."][bar] = [round(v["Avg."][0], 2) for v in values]
        data[f"Train on {SOURCES[src]}, Test on MMMLU"] = panel
    return data


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results_dir", default="results")
    p.add_argument("--out", default="figures/1_cross_domain.pdf", help="PDF path (a PNG is written next to it)")
    p.add_argument("--legacy", action="store_true",
                   help="compare INCLINE (FFN) with the vLLM base model, as the submitted paper")
    args = p.parse_args()
    data = figure1_data(Runs(args.results_dir, legacy=args.legacy))
    for setting, panel in data.items():
        print(setting)
        for metric, bars in panel.items():
            for bar, values in bars.items():
                print(f"  {metric:<5} {bar:<19}" + " / ".join(f"{v:+.2f}" if bar != "Baseline" else f"{v:.2f}"
                                                            for v in values))
    draw_bars(data, [MODEL_LABELS[m] for m in MODELS], list(BARS.values()), args.out, **LAYOUT)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
