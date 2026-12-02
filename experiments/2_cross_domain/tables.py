"""Tables of Sec. 4.2 and App. B, printed from a results directory (layout: clc.scoring):

  Table 5   change in RankC on MMMLU after cross-domain post-training, letter vs. option-text answers, averaged over
            the three models;
  Table 18  the same per model;
  Table 21  cross-domain transfer to MMMLU of methods trained or fitted on BMLAMA or XCSQA, per language (letter
            answers); the Avg. columns are the values of Figure 1 (figure1.py).

    python experiments/2_cross_domain/tables.py [--results_dir results] [--tables 5 18 21] [--legacy]

Bilingual en-X models are trained (or INCLINE fitted) on the source dataset and evaluated on the target languages it
shares with MMMLU (TARGETS = clc.config.TRANSFER_TARGETS); RTV fits one set of vectors per model and source dataset.
CLC = RankC between English and each target language, averaged over the targets; accuracy is averaged over English and
the targets (English averaged over the en-X pairs). Base rows are absolute (%), method rows are changes against the
un-intervened model scored the same way (clc.config.compared_with; text answers: the base model with text answers):
the vLLM base model for the post-trained models, base_hf for INCLINE (hidden) and RTV, and INCLINE (FFN)'s own run at
sigma 0 (--legacy: the vLLM base model, as the submitted paper). † marks a change whose 95% paired bootstrap CI over
test questions excludes zero (Table 5: each question's change averaged over the models first). "--": run missing from
the results directory.
"""
import argparse
import functools

import numpy as np

from clc.config import MODEL_LABELS, TRANSFER_TARGETS
from clc.metrics import language_scores, setting_scores
from clc.report import Runs, change, show, signed

TARGETS = TRANSFER_TARGETS["mmmlu"]
SOURCES = {"bmlama": "BMLAMA", "xcsqa": "XCSQA"}
MODELS = ("qwen", "gemma", "aya")
POST_TRAINING = ("mapo_bi", "lidr_bi", "dco_bi")
METHODS = POST_TRAINING + ("incline_ffn_bi", "incline_hidden_bi", "rtv_joint")  # rows of Table 21
LABELS = {"mapo_bi": "MAPO", "lidr_bi": "LIDR", "dco_bi": "DCO", "incline_ffn_bi": "INCLINE-F",
          "incline_hidden_bi": "INCLINE-H", "rtv_joint": "RTV"}
FORMATS = {"letter": "mmmlu", "text": "mmmlu-text"}  # answer format -> evaluation setting of the base model
ACC, CLC = 0, 1


def settings(res: Runs, src: str, method: str, fmt: str = "letter") -> tuple[tuple[str, str], tuple[str, str] | None]:
    """(setting, method folder) of a run of `method` trained on `src` and evaluated on MMMLU in answer format `fmt`,
    and of the un-intervened run it is compared with (None for the base model itself)."""
    ev = FORMATS[fmt]
    if method == "base":
        return (ev, "base"), None
    return (f"{src}_{ev}", method), res.compared_with(f"{src}_{ev}", method)


@functools.cache
def scores(res: Runs, per: str, setting: str, method: str, model: str, src: str):
    """clc.metrics.language_scores (per = "language") or setting_scores (per = "question") of one run on the target
    languages of `src`, computed once; None if the run is missing."""
    run = res.get(setting, model, method, TARGETS[src])
    if run is None:
        return None
    return language_scores(run) if per == "language" else setting_scores(run)


def language_values(res: Runs, src: str, model: str, method: str) -> dict | None:
    """{lang: (accuracy, CLC)} in %, with the averages under "Avg.": absolute for the base model, otherwise changes
    against the reference (English: CLC None). None if a run is missing."""
    run, ref = settings(res, src, method)
    values = scores(res, "language", *run, model, src)
    base = None if ref is None else scores(res, "language", *ref, model, src)
    if values is None or (ref is not None and base is None):
        return None
    if base is not None:
        values = {lang: (a - base[lang][0], None if c is None else c - base[lang][1])
                  for lang, (a, c) in values.items()}
    out = {lang: (100 * a, None if c is None else 100 * c) for lang, (a, c) in values.items()}
    out["Avg."] = (float(np.mean([a for a, _ in out.values()])),
                   float(np.mean([c for _, c in out.values() if c is not None])))
    return out


def clc_deltas(res: Runs, src: str, model: str, method: str, fmt: str) -> np.ndarray | None:
    """Per-question change in CLC (fraction) of a post-trained model against the base model, both scored in `fmt`."""
    run, ref = settings(res, src, method, fmt)
    values, base = scores(res, "question", *run, model, src), scores(res, "question", *ref, model, src)
    return None if values is None or base is None else values[CLC] - base[CLC]


def table21(res: Runs) -> None:
    print("Table 21: cross-domain transfer to MMMLU (letter answers); C = CLC (RankC with English), A = accuracy (%).")
    print("Base: absolute; methods: change vs. the un-intervened model under the same scorer (base; INCLINE-H, RTV: "
          f"base_hf; INCLINE-F: {'base' if res.legacy else 'its sigma-0 run'}).")
    for src, targets in TARGETS.items():
        langs = ["Avg.", "en", *targets]
        rows = [["Model", "Method", "M."] + langs]
        for model in MODELS:
            for method in ("base",) + METHODS:
                values = language_values(res, src, model, method)
                label = "Base" if method == "base" else "+" + LABELS[method]
                fmt = (lambda v: f"{v:.2f}") if method == "base" else signed
                for k, metric in ((CLC, "C"), (ACC, "A")):
                    first = [MODEL_LABELS[model] if method == "base" and k == CLC else "", label if k == CLC else "",
                             metric]
                    if values is None:
                        rows.append(first + ["--"] * len(langs))
                        continue
                    rows.append(first + ["--" if values[lang][k] is None else fmt(values[lang][k]) for lang in langs])
        print(f"\nTrain on {SOURCES[src]}, test on MMMLU")
        show(rows, left=3)


def table18(res: Runs) -> None:
    print("Table 18: change in RankC on MMMLU after cross-domain post-training, by answer format (letter: option "
          "letters; text: option texts, answer tokens only); † = 95% paired bootstrap CI excludes 0.")
    rows = [["Source", "Method"] + [f"{MODEL_LABELS[m]} {f}" for m in MODELS for f in ("Letter", "Text")]]
    for src in TARGETS:
        for method in POST_TRAINING:
            cells = []
            for model in MODELS:
                for fmt in FORMATS:
                    d = clc_deltas(res, src, model, method, fmt)
                    cells.append("--" if d is None else change(d))
            rows.append([SOURCES[src], LABELS[method]] + cells)
    show(rows)


def table5(res: Runs) -> None:
    print("Table 5: change in RankC on MMMLU after cross-domain post-training, letter vs. text answers, averaged over "
          f"{', '.join(MODEL_LABELS[m] for m in MODELS)}; † = 95% paired bootstrap CI excludes 0.")
    rows = [["Source", "Method", "Letter answers", "Text answers"]]
    for setting in FORMATS.values():  # per-question changes are averaged over the models: same questions needed
        ids = [res.ids(setting, m) for m in MODELS]
        if None not in ids and any(i != ids[0] for i in ids):
            raise ValueError(f"the base models' {setting} results cover different questions")
    for src in TARGETS:
        for method in POST_TRAINING:
            cells = []
            for fmt in FORMATS:
                per_model = [clc_deltas(res, src, model, method, fmt) for model in MODELS]
                cells.append("--" if any(d is None for d in per_model) else change(np.mean(per_model, axis=0)))
            rows.append([SOURCES[src], LABELS[method]] + cells)
    show(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results_dir", default="results")
    p.add_argument("--tables", nargs="+", default=["5", "18", "21"], choices=["5", "18", "21"])
    p.add_argument("--legacy", action="store_true",
                   help="compare INCLINE (FFN) with the vLLM base model, as the submitted paper")
    args = p.parse_args()
    res = Runs(args.results_dir, legacy=args.legacy)
    for t in args.tables:
        {"21": table21, "18": table18, "5": table5}[t](res)
        print()


if __name__ == "__main__":
    main()
