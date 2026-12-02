"""Tables of Sec. 5.1 and App. B, printed from a results directory (layout: clc.scoring):

  Figure 2  GEOMLAMA CLC and accuracy of methods trained or fitted on BMLAMA, MMMLU or XCSQA (the values drawn by
            figure2.py, here with significance marks);
  Table 6   the answer-divergent questions, Qwen2.5 post-trained on BMLAMA;
  Table 7   sizes of the answer-convergent and answer-divergent subsets;
  Table 22  GEOMLAMA prompts that name the country (language x country grid), and the averages quoted in Sec. 5.1.

    python experiments/3_geomlama/tables.py [--results_dir results] [--data_dir data] [--tables 2 6 7 22]

GEOMLAMA (clc.geomlama): each language asks about its own country without naming it (en: US, zh: China, hi: India,
fa: Iran, sw: Kenya). Target-language candidates are mapped to the English order before RankC and before comparing
gold answers; the defective Hindi concepts are excluded from RankC and from the subsets (accuracy keeps all 125
questions; on the grid, the excluded concepts are dropped everywhere). Bilingual en-X models are trained (or INCLINE
fitted) on the source dataset for the target languages it shares with GEOMLAMA (PAIRS = clc.config.TRANSFER_TARGETS);
RTV fits one set of vectors per model and source. CLC = RankC averaged over the en-X pairs; accuracy is averaged over
English and the targets. Baselines are absolute (%); changes are against the un-intervened model scored the same way
(clc.config.compared_with; the same in default and legacy mode): the base model for MAPO, LIDR and DCO, and for the
inference-time methods the base model under their own scorer (INCLINE (FFN): the same run at sigma 0,
results/<source>_geomlama/<model>/incline_ffn_bi_sigma0; INCLINE (hidden), RTV: base_hf). INCLINE never intervenes on
English, whose results are the base model's. † marks a change whose 95% paired bootstrap CI over questions excludes
zero. "--": run missing from the results directory.
"""
import argparse

import numpy as np

from clc.config import DATASETS, MODEL_LABELS, TRANSFER_TARGETS
from clc.geomlama import concepts_of, grid_scores, pair_scores, read_grid_meta, setting_scores
from clc.report import Runs, change, change_kept, show, signed

PAIRS = TRANSFER_TARGETS["geomlama"]
SOURCES = {"bmlama": "BMLAMA", "mmmlu": "MMMLU", "xcsqa": "XCSQA"}
MODELS = ("qwen", "gemma", "aya")
POST_TRAINING = ("mapo_bi", "lidr_bi", "dco_bi")
METHODS = ("incline_ffn_bi", "incline_hidden_bi", "rtv_joint") + POST_TRAINING  # Figure 2 order
LABELS = {"incline_ffn_bi": "INCLINE (FFN)", "incline_hidden_bi": "INCLINE (hidden)", "rtv_joint": "RTV",
          "mapo_bi": "MAPO", "lidr_bi": "LIDR", "dco_bi": "DCO"}
TABLE6 = ("bmlama", "qwen", ["zh", "fa"])  # source, model, pairs of Table 6
TABLE7 = list(DATASETS["geomlama"].langs[1:])  # zh hi fa sw


def scores(run: dict | None) -> list | None:
    """clc.geomlama.PairScores of every en-X pair of a GEOMLAMA run."""
    if run is None:
        return None
    return [pair_scores(en, x, lang, concepts_of(en.ids)) for lang, (en, x) in run.items()]


def reference_run(res: Runs, src: str, model: str, method: str) -> dict | None:
    """The un-intervened run a GEOMLAMA run of `method` is compared with ({x: (English, x)})."""
    setting, ref = res.compared_with(f"{src}_geomlama", method)
    return res.get(setting, model, ref, PAIRS[src])


def item_accuracy(pairs: list) -> np.ndarray:
    """Per-question accuracy over English and the targets (English averaged over the pairs), as setting_scores."""
    return (np.mean([p.acc_en for p in pairs], axis=0) + np.sum([p.acc_x for p in pairs], axis=0)) / (len(pairs) + 1)


def changes(res: Runs, src: str, model: str, method: str) -> tuple | None:
    """(CLC changes [pairs, questions], kept questions [pairs, questions], accuracy changes [questions]) of a method
    trained on `src` against its reference, or None if a run is missing."""
    run = scores(res.get(f"{src}_geomlama", model, method, PAIRS[src]))
    ref = scores(reference_run(res, src, model, method))
    if run is None or ref is None:
        return None
    clc = np.array([m.clc - b.clc for m, b in zip(run, ref)])
    return clc, np.array([b.keep for b in ref]), item_accuracy(run) - item_accuracy(ref)


def figure2_values(res: Runs) -> dict:
    """{(src, model): {"Baseline" | method: (CLC, accuracy) in % or None}}: baseline absolute, methods as changes."""
    out = {}
    for src in PAIRS:
        for model in MODELS:
            base = scores(res.get("geomlama", model, "base", PAIRS[src]))
            row = {"Baseline": None if base is None else setting_scores(base)}
            for method in METHODS:
                c = changes(res, src, model, method)
                row[method] = None if c is None else (
                    float(100 * ((c[0] * c[1]).sum(1) / c[1].sum(1)).mean()), float(100 * c[2].mean()))
            out[src, model] = row
    return out


def figure2(res: Runs) -> None:
    print("Figure 2: GEOMLAMA CLC and accuracy (%) of methods trained or fitted on the source dataset. Baseline: "
          "absolute; methods: change vs. the un-intervened model under the same scorer; † = 95% paired bootstrap CI "
          "excludes 0 (not shown in the figure).")
    rows = [["Source", "Method"] + [f"{MODEL_LABELS[m]} {k}" for k in ("CLC", "Acc.") for m in MODELS]]
    for src in PAIRS:
        base = [scores(res.get("geomlama", model, "base", PAIRS[src])) for model in MODELS]
        values = [setting_scores(b) if b is not None else None for b in base]
        rows.append([SOURCES[src], "Baseline"] + ["--" if v is None else f"{v[k]:.2f}" for k in (0, 1) for v in values])
        for method in METHODS:
            c = [changes(res, src, model, method) for model in MODELS]
            rows.append(["", "+ " + LABELS[method]]
                        + ["--" if x is None else change_kept(x[0], x[1]) for x in c]
                        + ["--" if x is None else change(x[2]) for x in c])
    show(rows)


def table7(res: Runs) -> None:
    print("Table 7: sizes of the answer-convergent and answer-divergent subsets of GEOMLAMA (gold answers after "
          "aligning the candidates; the excluded Hindi concepts are in neither subset).")
    sizes = set()
    for model in MODELS:
        run = scores(res.get("geomlama", model, "base", TABLE7))
        if run is not None:
            sizes.add(tuple((int((~p.divergent & p.keep).sum()), int((p.divergent & p.keep).sum())) for p in run))
    if len(sizes) > 1:
        raise ValueError("the base models' results disagree on the gold answers")
    rows = [["Subset", ""] + [f"en-{x}" for x in TABLE7]]
    for k, name in enumerate(("Convergent", "Divergent")):
        rows.append([name, ""] + (["--"] * len(TABLE7) if not sizes else [str(s[k]) for s in next(iter(sizes))]))
    show(rows)


def table6(res: Runs) -> None:
    src, model, xs = TABLE6
    print(f"Table 6: answer-divergent GEOMLAMA questions, {MODEL_LABELS[model]} post-trained on {SOURCES[src]}; CLC "
          "and accuracy (%) in English and the target language. Baseline: absolute; methods: change; † = 95% paired "
          "bootstrap CI excludes 0 (the paper prints no marks).")
    base = scores(res.get("geomlama", model, "base", xs))
    if base is None:
        print("--")
        return
    select = {x: p.divergent & p.keep for x, p in zip(xs, base)}
    rows = [["Method", ""] + [f"{k} (en-{x}, n={int(select[x].sum())})" for x in xs for k in ("CLC", "Acc_en",
                                                                                              f"Acc_{x}")]]
    rows.append(["Baseline", ""] + [f"{100 * v[select[x]].mean():.2f}" for x, p in zip(xs, base)
                                    for v in (p.clc, p.acc_en, p.acc_x)])
    for method in POST_TRAINING:
        run = scores(res.get(f"{src}_geomlama", model, method, xs))
        rows.append([LABELS[method], ""] + (["--"] * 3 * len(xs) if run is None else [
            change((m - b)[select[x]]) for x, mp, bp in zip(xs, run, base)
            for m, b in ((mp.clc, bp.clc), (mp.acc_en, bp.acc_en), (mp.acc_x, bp.acc_x))]))
    show(rows)


def grid_values(res: Runs, data_dir: str, src: str, model: str, x: str, method: str) -> tuple | None:
    """Same-country RankC(en, X) and X accuracy per kept grid question (clc.geomlama.grid_scores), or None."""
    run = res.get("geomlama-grid" if method == "base" else f"{src}_geomlama-grid", model, method, [x])
    if run is None:
        return None
    en, tx = run[x]
    meta = read_grid_meta(data_dir, x)
    return grid_scores(en, tx, x, [meta[i] for i in en.ids])


def table22(res: Runs, data_dir: str) -> None:
    print("Table 22: GEOMLAMA prompts that name the country, asked in English and in the target language about each "
          "of the five countries. CLC: same-country RankC between English and the target language; Acc.: target-"
          "language accuracy (%). Base: absolute; methods: change vs. base; † = 95% paired bootstrap CI excludes 0.")
    rows = [["Source", "Model", "Pair", "Base CLC", "Base Acc."]
            + [f"{LABELS[m]} {k}" for m in POST_TRAINING for k in ("CLC", "Acc.")]]
    summary = {m: [] for m in ("base",) + POST_TRAINING}
    for src, xs in PAIRS.items():
        for model in MODELS:
            for x in xs:
                base = grid_values(res, data_dir, src, model, x, "base")
                row = [SOURCES[src], MODEL_LABELS[model], f"en-{x}"]
                row += ["--", "--"] if base is None else [f"{100 * v.mean():.2f}" for v in base]
                if base is not None:
                    summary["base"].append([100 * v.mean() for v in base])
                for method in POST_TRAINING:
                    m = None if base is None else grid_values(res, data_dir, src, model, x, method)
                    row += ["--", "--"] if m is None else [change(a - b) for a, b in zip(m, base)]
                    if m is not None:
                        summary[method].append([100 * (a - b).mean() for a, b in zip(m, base)])
                rows.append(row)
    show(rows, left=3)
    print(f"\nMean over the {len(summary['base'])} settings (Sec. 5.1):")
    for method, values in summary.items():
        if values:
            clc, acc = np.mean(values, axis=0)
            fmt = (lambda v: f"{v:.2f}") if method == "base" else signed
            print(f"  {'Base' if method == 'base' else LABELS[method]:<5} CLC {fmt(clc)}, accuracy {fmt(acc)}"
                  f" ({len(values)} settings)")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results_dir", default="results")
    p.add_argument("--data_dir", default="data", help="for the country and Uid of the grid prompts (Table 22)")
    p.add_argument("--tables", nargs="+", default=["2", "6", "7", "22"], choices=["2", "6", "7", "22"],
                   help="2 = the values of Figure 2")
    args = p.parse_args()
    res = Runs(args.results_dir)
    for t in args.tables:
        {"2": lambda: figure2(res), "7": lambda: table7(res), "6": lambda: table6(res),
         "22": lambda: table22(res, args.data_dir)}[t]()
        print()


if __name__ == "__main__":
    main()
