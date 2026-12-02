"""Tables of Sec. 4.1 and App. B, printed from a results directory (layout: clc.scoring):

  Table 3   in-domain CLC and accuracy, bilingual and joint-language training, with significance marks;
  Table 19  in-domain MMMLU on all test items and on Global-MMLU's culturally agnostic (CA) and sensitive (CS) ones;
  Table 20  per-language results of the joint-language methods.

    python experiments/1_in_domain/tables.py [--results_dir results] [--data_dir data] [--tables 3 19 20] [--legacy]

CLC = RankC between English and each target language, averaged over the targets; accuracy is averaged over English
and the targets (bilingual runs: English averaged over the en-X pairs). Base rows are absolute (%); method rows are
changes against the un-intervened model scored the same way (clc.config.compared_with): the vLLM base model for the
post-trained models, base_hf for INCLINE (hidden) and RTV, and INCLINE (FFN)'s own run at sigma 0. --legacy compares
INCLINE (FFN) with the vLLM base model, as the submitted paper. † marks a change whose 95% paired bootstrap CI over
test questions excludes zero. "n/a": not applicable; "--": run missing from the results directory.
"""
import argparse

import numpy as np

from clc.config import DATASETS, MODEL_LABELS, TRAINING_DATASETS
from clc.data import mmmlu_culture_labels
from clc.metrics import language_scores, setting_scores
from clc.report import Runs, change, show, signed

MODELS = ("qwen", "gemma", "aya")
LABELS = {"incline_ffn_bi": "INCLINE (FFN)", "incline_hidden_bi": "INCLINE (hidden)", "rtv_joint": "RTV",
          "calm_joint": "CALM", "mapo_bi": "MAPO", "mapo_joint": "MAPO", "lidr_bi": "LIDR", "lidr_joint": "LIDR",
          "dco_bi": "DCO", "dco_joint": "DCO"}
TABLE3 = [  # bilingual run, joint run of each row
    ("incline_ffn_bi", None), ("incline_hidden_bi", None), (None, "rtv_joint"), (None, "calm_joint"),
    ("mapo_bi", "mapo_joint"), ("lidr_bi", "lidr_joint"), ("dco_bi", "dco_joint"),
]
TABLE19 = ["incline_ffn_bi", "incline_hidden_bi", "rtv_joint", "calm_joint", "mapo_bi", "lidr_bi", "dco_bi"]
TABLE20 = ["calm_joint", "mapo_joint", "lidr_joint", "dco_joint", "rtv_joint"]
COLUMNS20 = {"mmmlu": "en ar de es fr hi id it ja ko pt sw yo zh bn".split()}  # the paper's order; others: DATASETS
ACC, CLC = 0, 1


class Results(Runs):
    """clc.report.Runs on the in-domain test sets (all target languages), with each run's per-question and
    per-language scores, cached; a missing run gives None."""

    def run(self, setting: str, model: str, method: str) -> dict | None:
        return self.get(setting, model, method, list(DATASETS[setting].langs[1:]))

    def _cached(self, key: tuple, compute):
        if key not in self.cache:
            run = self.run(*key[1:])
            self.cache[key] = None if run is None else compute(run)
        return self.cache[key]

    def metric(self, setting: str, model: str, method: str, k: int) -> np.ndarray | None:
        """Per-question accuracy (k = ACC) or CLC (k = CLC) of one run."""
        items = self._cached(("items", setting, model, method), setting_scores)
        return None if items is None else items[k]

    def languages(self, setting: str, model: str, method: str) -> dict | None:
        """{lang: (accuracy, CLC)} of one run (English: CLC None)."""
        return self._cached(("languages", setting, model, method), language_scores)

    def reference_metric(self, dataset: str, model: str, method: str, k: int) -> np.ndarray | None:
        """metric() of the run that `method` is compared with."""
        setting, ref = self.compared_with(dataset, method)
        return self.metric(setting, model, ref, k)


def absolute(scores: np.ndarray | None, mask: np.ndarray | None = None) -> str:
    if scores is None:
        return "--"
    return f"{100 * (scores if mask is None else scores[mask]).mean():.2f}"


def cell(scores: np.ndarray | None, ref: np.ndarray | None, mask: np.ndarray | None = None) -> str:
    """Mean per-question change (points) with † if its 95% paired bootstrap CI excludes zero."""
    if scores is None or ref is None:
        return "--"
    return change(scores - ref if mask is None else (scores - ref)[mask])


def table3(res: Results) -> None:
    print("Table 3: in-domain CLC and accuracy (%). Base: absolute; methods: change vs. the un-intervened model under "
          "the same scorer; † = 95% paired bootstrap CI excludes 0.")
    print("Columns: bilingual English-pivot training [CLC BMLAMA MMMLU XCSQA | Acc. BMLAMA MMMLU XCSQA], "
          "then joint-language training [same].")
    columns = [f"{m} {DATASETS[d].label}" for m in ("CLC", "Acc") for d in TRAINING_DATASETS]
    rows = [["Model", "Method"] + columns + columns]
    for model in MODELS:
        cells = [absolute(res.metric(d, model, "base", k)) for k in (CLC, ACC) for d in TRAINING_DATASETS]
        rows.append([MODEL_LABELS[model], "Base"] + cells + cells)
        for bilingual, joint in TABLE3:
            cells = []
            for method in (bilingual, joint):
                for k in (CLC, ACC):
                    for d in TRAINING_DATASETS:
                        if method is None:
                            cells.append("n/a")
                            continue
                        cells.append(cell(res.metric(d, model, method, k), res.reference_metric(d, model, method, k)))
            rows.append(["", "+ " + LABELS[bilingual or joint]] + cells)
    show(rows)


def table19(res: Results, data_dir: str) -> None:
    labels = mmmlu_culture_labels(data_dir)
    print("Table 19: in-domain MMMLU on all test items and on Global-MMLU's culturally agnostic (CA) and culturally "
          "sensitive (CS) questions.")
    print("Base: absolute (%); methods: change vs. the un-intervened model under the same scorer (bilingual where "
          "available; CALM and RTV joint-language); † = 95% paired bootstrap CI excludes 0.")
    masks = {}
    for model in MODELS:
        ids = res.ids("mmmlu", model) or []
        masks[model] = {"All": None, **{s: np.array([labels.get(i) == s for i in ids]) for s in ("CA", "CS")}}
        print(f"{MODEL_LABELS[model]}: n = {len(ids)} (CA {int(masks[model]['CA'].sum())}, "
              f"CS {int(masks[model]['CS'].sum())})")
    rows = [["Method", ""] + [f"{MODEL_LABELS[m]} {s}" for m in MODELS for s in ("All", "CA", "CS")]]
    for k, name in ((CLC, "RankC"), (ACC, "Accuracy")):
        rows.append([name, ""])
        rows.append(["Base", ""] + [absolute(res.metric("mmmlu", model, "base", k), mask)
                                    for model in MODELS for mask in masks[model].values()])
        for method in TABLE19:
            rows.append(["+ " + LABELS[method], ""] + [
                cell(res.metric("mmmlu", model, method, k), res.reference_metric("mmmlu", model, method, k), mask)
                for model in MODELS for mask in masks[model].values()])
    show(rows)


def table20(res: Results) -> None:
    print("Table 20: per-language results of joint-language training; C = CLC (RankC with English), A = accuracy (%).")
    print("Base: absolute; methods: change vs. base (RTV: vs. the un-intervened model under its scorer).")
    for dataset in TRAINING_DATASETS:
        langs = COLUMNS20.get(dataset, list(DATASETS[dataset].langs))
        rows = [["Model", "Method", "M.", "Avg."] + langs]
        for model in MODELS:
            for method in ["base"] + TABLE20:
                scores = res.languages(dataset, model, method)
                ref_setting, ref_method = res.compared_with(dataset, method)
                ref = res.languages(ref_setting, model, ref_method) if method != "base" else None
                label = "Base" if method == "base" else "+" + LABELS[method]
                for k, metric in ((CLC, "C"), (ACC, "A")):
                    first = [MODEL_LABELS[model] if method == "base" and k == CLC else "", label if k == CLC else "",
                             metric]
                    if scores is None or (method != "base" and ref is None):
                        rows.append(first + ["--"] * (len(langs) + 1))
                        continue
                    values = {lang: v[k] for lang, v in scores.items()}
                    if ref is not None:
                        values = {lang: None if v is None else v - ref[lang][k] for lang, v in values.items()}
                    fmt = (lambda v: f"{v:.2f}") if method == "base" else signed
                    avg = np.mean([v for v in values.values() if v is not None])
                    rows.append(first + [fmt(100 * avg)] + ["--" if values[lang] is None else fmt(100 * values[lang])
                                                            for lang in langs])
        print(f"\n{DATASETS[dataset].label}")
        show(rows, left=3)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results_dir", default="results")
    p.add_argument("--data_dir", default="data", help="for the Global-MMLU labels of Table 19")
    p.add_argument("--tables", nargs="+", default=["3", "19", "20"], choices=["3", "19", "20"])
    p.add_argument("--legacy", action="store_true",
                   help="compare INCLINE (FFN) with the vLLM base model, as the submitted paper")
    args = p.parse_args()
    res = Results(args.results_dir, legacy=args.legacy)
    for t in args.tables:
        {"3": lambda: table3(res), "19": lambda: table19(res, args.data_dir), "20": lambda: table20(res)}[t]()
        print()


if __name__ == "__main__":
    main()
