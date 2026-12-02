"""Shared parts of the two INCLINE variants (ffn.py, hidden.py): alignment data, settings, command line and the loop
that fits each en-X pair and writes the results.

INCLINE (Wang et al., ACL 2025) fits one least-squares matrix per layer that maps target-language representations to
English ones, from the first 500 en-X training pairs (data/pairs/<dataset>/en-<x>.json, the DCO pairs in training
order; only their prompts are used). As in the official code, odd-indexed pairs are encoded as "X en" (source) and
"en en" (target), and each representation is averaged over the tokens. At test time, the representation h of the
last token before the answer is replaced at every layer by h + sigma * h W. Only target-language inputs are
intervened on (English is not), so a run stores the target language only:
    results/<setting>/<model>/<method>/en-<x>/<x>.json
<setting> is the evaluation dataset in-domain and <train>_<eval> for transfers (bmlama_mmmlu, xcsqa_geomlama, ...).
Results at the paper's sigma 0.1 go to <method>, other strengths to <method>_sigma<sigma> (e.g. incline_ffn_bi_sigma0,
the un-intervened FFN pipeline that INCLINE (FFN) is compared with; clc.config.compared_with).
"""
import argparse
import json

from clc.config import MODELS, TRAINING_DATASETS, evaluations, model_key, setting_name, target_langs
from clc.data import pairs_path, split_items
from clc.scoring import result_dir, save_result

FIT_PAIRS = 500
DEFAULT_SIGMA = 0.1


def fit_sentences(pairs: list[dict], n: int = FIT_PAIRS) -> tuple[list[str], list[str]]:
    """Source (target-language) and target (English) sentences of the first n training pairs; odd-indexed pairs are
    encoded as "X en" and "en en"."""
    src, tgt = [], []
    for i, p in enumerate(pairs[:n]):
        en, x = p["prompt_1"], p["prompt_2"]
        src.append(x if i % 2 == 0 else x + " " + en)
        tgt.append(en if i % 2 == 0 else en + " " + en)
    return src, tgt


def method_name(method: str, sigma: float) -> str:
    """Result folder of a run: <method> at the paper's sigma, <method>_sigma<sigma> otherwise."""
    return method if sigma == DEFAULT_SIGMA else f"{method}_sigma{sigma:g}"


def runs_by_target(train_dataset: str, datasets: list[str]) -> dict[str, list[tuple[str, str]]]:
    """{target language: [(setting, evaluation dataset)]}: the settings that use the en-X alignment of each target,
    so that every pair is fitted once."""
    out: dict[str, list[tuple[str, str]]] = {}
    for ev in datasets:
        for x in target_langs(train_dataset, ev):
            out.setdefault(x, []).append((setting_name(train_dataset, ev), ev))
    return out


def parser(doc: str, method: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, help=f"one of {list(MODELS)} or a Hugging Face id")
    p.add_argument("--train_dataset", required=True, choices=TRAINING_DATASETS,
                   help="dataset whose training pairs the alignment matrices are fitted on")
    p.add_argument("--datasets", nargs="+", default=None,
                   help="evaluation datasets (default: the paper's: in-domain, MMMLU from BMLAMA/XCSQA, GEOMLAMA)")
    p.add_argument("--targets", nargs="+", default=None, help="only these target languages")
    p.add_argument("--sigmas", nargs="+", type=float, default=[DEFAULT_SIGMA],
                   help="intervention strengths (0 = no intervention)")
    p.add_argument("--method", default=method, help="result folder name")
    p.add_argument("--legacy", action="store_true", help="as for the submitted paper (see README.md)")
    p.add_argument("--data_dir", default="data")
    p.add_argument("--results_dir", default="results")
    p.add_argument("--overwrite", action="store_true", help="re-score runs whose result file exists")
    return p


def run(p: argparse.ArgumentParser, args, variant: str, load_model, fit, score) -> None:
    """Fit each en-X pair once and score its settings at every sigma; missing results only (unless --overwrite).

    load_model(hf_id) -> model; fit(model, pairs, x) -> matrices;
    score(model, ids, items, matrices or None, sigmas) -> {sigma: LangResult} (None: no intervention, all sigmas 0).
    """
    datasets = args.datasets or evaluations(args.train_dataset)
    for ev in datasets:
        if ev not in evaluations(args.train_dataset):
            p.error(f"no {args.train_dataset} -> {ev} setting in the paper")
    name, key = MODELS.get(args.model, args.model), model_key(args.model)

    def path(setting, sigma, x):
        return result_dir(args.results_dir, setting, key, method_name(args.method, sigma), x) / f"{x}.json"

    lm = None
    for x, runs in sorted(runs_by_target(args.train_dataset, datasets).items()):
        if args.targets and x not in args.targets:
            continue
        todo = {(setting, ev): [s for s in args.sigmas if args.overwrite or not path(setting, s, x).exists()]
                for setting, ev in runs}  # the missing strengths of each setting
        todo = {key: sigmas for key, sigmas in todo.items() if sigmas}
        if not todo:
            continue
        lm = lm or load_model(name)
        matrices = None
        if any(s != 0 for sigmas in todo.values() for s in sigmas):
            pairs = json.loads(pairs_path(args.data_dir, args.train_dataset, f"en-{x}").read_text(encoding="utf-8"))
            matrices = fit(lm, pairs, x)
        for (setting, ev), sigmas in todo.items():
            ids, items = split_items(args.data_dir, ev, "test", x, args.legacy)
            for s, result in score(lm, ids, items, matrices, sigmas).items():
                result.meta = {"model": name, "method": variant, "train_dataset": args.train_dataset, "dataset": ev,
                               "lang": x, "sigma": s, "legacy": args.legacy}
                save_result(path(setting, s, x), result)
                print(f"{path(setting, s, x)}: accuracy {result.accuracy:.4f}", flush=True)
