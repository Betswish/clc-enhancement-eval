"""RTV: the recall and translation vectors of Lu et al. (EMNLP 2025, "Paths Not Taken"; github.com/mlu108/
paths_not_taken), with the candidate ranking used for all methods (Sec. 3.2; App. A.4 and Table 16; results in
Tables 3, 19, 20 and Figures 1, 2). Also scores the un-intervened model under the same scorer (`base_hf`), the reference
of RTV and INCLINE (hidden).

Two language-independent vectors are added to the residual stream (the input of a decoder layer) at the token before
the answer (clc.hfscoring; none for a GEOMLAMA prompt that starts with the mask, which has no such token; --legacy: at
its first token, as for the submitted paper):
- recall vector: the mean input of layer l_r at the last token of 5-shot prompts (100 per language, demonstrations
  drawn from the same language), added at layer l_r scaled by s;
- translation vector: the mean input of layer l_t at the last token of word-translation prompts ("Translate a word
  from English to {language}. Word: '{English answer}'. Translated: '", the option text for multiple choice) minus that
  of the zero-shot target-language prompts, both with the recall vector applied; added at layer l_t.
One vector set per model and training dataset, from its fit split (the first 300 training questions) in all its
languages, added to every input, English included. The configuration is chosen on the dev split (the first
--dev_items items per language) by mean accuracy: (l_r, s) over layers 0-5 x scales 1-5, then l_t within 75-93% of
the depth or none; ties go to the earlier (weaker, shallower) setting. Transfers (to MMMLU, GEOMLAMA) recompute the
vectors from the training dataset's fit items in the evaluated languages and keep the in-domain configuration.

    python methods/rtv/rtv.py base  --model qwen --dataset bmlama   # base_hf (also on mmmlu, xcsqa, geomlama)
    python methods/rtv/rtv.py sweep --model qwen --dataset bmlama   # dev selection: results/bmlama/qwen/rtv_joint/dev/
    python methods/rtv/rtv.py test  --model qwen --dataset bmlama   # in-domain test
    python methods/rtv/rtv.py test  --model qwen --dataset bmlama --eval_dataset mmmlu   # transfer
    python methods/rtv/table16.py                                   # Table 16 from the saved configurations

Results: results/<setting>/<model>/rtv_joint/<lang>.json and results/<dataset>/<model>/base_hf/<lang>.json.
By default BMLAMA is scored on its cloze texts, also for fitting the vectors and choosing the configuration; --legacy
uses the prompt + answer texts of the submitted paper (clc.data.split_items) and its first-token intervention on
prompts that start with the mask, and reproduces its numbers. Write each mode to its own --results_dir.
"""
import argparse
import functools
import json
import random
from pathlib import Path

import numpy as np
import torch

from clc.config import DATASETS, MODELS, TRAINING_DATASETS, evaluations, model_key, setting_name, target_langs
from clc.data import split_items
from clc.hfscoring import DEVICE, HFScorer, context, text, to_result
from clc.metrics import item_accuracy, item_rankc
from clc.scoring import result_dir, save_result

NAMES = {"ar": "Arabic", "bn": "Bengali", "ca": "Catalan", "de": "German", "el": "Greek", "es": "Spanish",
         "fa": "Persian", "fr": "French", "he": "Hebrew", "hi": "Hindi", "hu": "Hungarian", "id": "Indonesian",
         "it": "Italian", "ja": "Japanese", "ko": "Korean", "nl": "Dutch", "pl": "Polish", "pt": "Portuguese",
         "ru": "Russian", "sw": "Swahili", "tr": "Turkish", "uk": "Ukrainian", "ur": "Urdu", "vi": "Vietnamese",
         "yo": "Yoruba", "zh": "Chinese"}
RECALL_LAYERS, SCALES = range(6), range(1, 6)
N_ICL, N_SHOTS = 100, 5  # 5-shot prompts per language for the recall vector


# ---------------------------------------------------------------- prompts and vectors
def icl_prompts(fit: list, rng: random.Random, n: int = N_ICL) -> list[str]:
    """5-shot prompts: each of the first n fit items after N_SHOTS other fit items with their gold answers."""
    out = []
    for i in range(min(n, len(fit))):
        demos = rng.sample([j for j in range(len(fit)) if j != i], N_SHOTS)
        out.append("\n\n".join(text(fit[j].prompt, fit[j].gold_answers[0]) for j in demos)
                   + "\n\n" + context(fit[i].prompt))
    return out


def english_answer(prompt: str, answer: str) -> str:
    """The English gold answer as a word or phrase: the option text for multiple choice, else the answer string."""
    letter = answer.strip()
    for line in prompt.split("\n"):
        if len(letter) == 1 and line.startswith(f"{letter}. "):
            return line[3:].strip()
    return answer.strip().rstrip(".").strip()


def translation_prompts(fit: dict[str, list], langs: list[str]) -> tuple[list[str], list[str]]:
    """Word-translation prompts (English gold answers into each target language) and the zero-shot task prompts of
    the target languages."""
    trans = [f"Translate a word from English to {NAMES[x].lower()}. Word: "
             f"'{english_answer(ex.prompt, ex.gold_answers[0])}'. Translated: '"
             for x in langs if x != "en" for ex in fit["en"]]
    task = [context(ex.prompt) for x in langs if x != "en" for ex in fit[x]]
    return trans, task


def translation_layers(n_layers: int) -> list[int]:
    """Candidate translation layers: 75-93% of the model depth, as in the original."""
    return list(range(round(0.75 * n_layers), round(0.93 * n_layers) + 1))


def cached(path: Path, compute) -> dict:
    """{layer: vector} from path, computed and saved first if missing."""
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({layer: v.cpu() for layer, v in compute().items()}, path)
    return {layer: v.to(DEVICE) for layer, v in torch.load(path).items()}


def recall_vectors(lm: HFScorer, fit: dict[str, list], langs: list[str], cache: Path) -> dict:
    """Recall vectors of every candidate layer (one random generator for the demonstrations of all languages)."""
    def compute():
        rng = random.Random(0)
        prompts = [p for x in langs for p in icl_prompts(fit[x], rng)]
        return lm.mean_states(prompts, list(RECALL_LAYERS))
    return cached(cache / "recall.pt", compute)


def translation_vectors(lm: HFScorer, fit: dict[str, list], langs: list[str], recall_add: dict, cache: Path,
                        tag: str) -> dict:
    """Translation vectors of every candidate layer, computed with the recall vector applied (recall_add)."""
    def compute():
        trans, task = translation_prompts(fit, langs)
        layers = translation_layers(lm.n_layers)
        mt, mc = lm.mean_states(trans, layers, recall_add), lm.mean_states(task, layers, recall_add)
        return {layer: mt[layer] - mc[layer] for layer in layers}
    return cached(cache / f"translation_{tag}.pt", compute)


def best_recall(scores: dict[tuple[int, int], float]) -> tuple[int, int]:
    """(layer, scale) with the highest dev accuracy; ties go to the smaller scale, then the shallower layer."""
    return max(((layer, s) for s in SCALES for layer in RECALL_LAYERS), key=lambda ls: scores[ls])


# ---------------------------------------------------------------- stages
def fit_items(args, langs: list[str]) -> dict[str, list]:
    return {x: split_items(args.data_dir, args.dataset, "fit", x, args.legacy)[1] for x in langs}


def vector_cache(args, langs: list[str]) -> Path:
    """Vectors of one model, training dataset (and BMLAMA text format) and language set."""
    tag = args.dataset + ("-legacy" if args.legacy and args.dataset == "bmlama" else "")
    sub = "all" if langs == list(DATASETS[args.dataset].langs) else "-".join(langs)
    return Path(args.cache_dir) / "rtv" / model_key(args.model) / tag / sub


def dev_dir(args) -> Path:
    return result_dir(args.results_dir, args.dataset, model_key(args.model), "rtv_joint") / "dev"


def evaluate(lm: HFScorer, items_by_lang: dict[str, list], add: dict | None, legacy: bool):
    """Mean accuracy (%) per language and RankC(en, X) (%) per target language."""
    res = {x: lm.rank(items, add, intervene_answer_first=legacy) for x, items in items_by_lang.items()}
    acc = {x: float(item_accuracy(r[0], r[1]).mean() * 100) for x, r in res.items()}
    clc = {x: float(item_rankc(res["en"][0], r[0]).mean() * 100) for x, r in res.items() if x != "en"}
    return acc, clc


def sweep(args, load) -> None:
    out = dev_dir(args)
    if (out / "config.json").exists():
        print(f"{out}/config.json exists")
        return
    lm = load()
    out.mkdir(parents=True, exist_ok=True)
    langs = list(DATASETS[args.dataset].langs)
    dev = {x: split_items(args.data_dir, args.dataset, "dev", x, args.legacy)[1][:args.dev_items] for x in langs}
    fit = fit_items(args, langs)
    cache = vector_cache(args, langs)
    log = []

    def run(name: str, add: dict | None) -> float:
        acc, clc = evaluate(lm, dev, add, args.legacy)
        log.append({"config": name, "acc": float(np.mean(list(acc.values()))),
                    "clc": float(np.mean(list(clc.values()))), "acc_by_lang": acc, "clc_by_lang": clc})
        print(f"{args.dataset} {args.model} {name}: acc {log[-1]['acc']:.2f} RankC {log[-1]['clc']:.2f}", flush=True)
        (out / "sweep.json").write_text(json.dumps(log, indent=1))
        return log[-1]["acc"]

    run("base", None)
    recall = recall_vectors(lm, fit, langs, cache)
    scores = {(layer, s): run(f"recall l{layer} s{s}", {layer: s * recall[layer]})
              for s in SCALES for layer in RECALL_LAYERS}
    l_r, s = best_recall(scores)
    recall_add = {l_r: s * recall[l_r]}
    trans = translation_vectors(lm, fit, langs, recall_add, cache, f"l{l_r}s{s}")
    best_acc, l_t = scores[(l_r, s)], None
    for layer in translation_layers(lm.n_layers):
        add = {**recall_add, layer: recall_add.get(layer, 0) + trans[layer]}
        acc = run(f"recall l{l_r} s{s} + translation l{layer}", add)
        if acc > best_acc:
            best_acc, l_t = acc, layer
    config = {"recall_layer": l_r, "recall_scale": s, "translation_layer": l_t, "dev_acc": best_acc,
              "dev_items": args.dev_items}
    (out / "config.json").write_text(json.dumps(config, indent=1))
    print(f"{out}/config.json: {config}")


def test(args, load) -> None:
    config = json.loads((dev_dir(args) / "config.json").read_text())
    ev = args.eval_dataset or args.dataset
    langs = list(DATASETS[ev].langs) if ev == args.dataset else ["en"] + target_langs(args.dataset, ev)
    out = result_dir(args.results_dir, setting_name(args.dataset, ev), model_key(args.model), "rtv_joint")
    if not pending(args, out, langs):
        return
    lm = load()
    fit = fit_items(args, langs)
    cache = vector_cache(args, langs)
    l_r, s, l_t = config["recall_layer"], config["recall_scale"], config["translation_layer"]
    add = {l_r: s * recall_vectors(lm, fit, langs, cache)[l_r]}
    if l_t is not None:
        add[l_t] = add.get(l_t, 0) + translation_vectors(lm, fit, langs, add, cache, f"l{l_r}s{s}")[l_t]
    meta = {"model": MODELS.get(args.model, args.model), "method": "rtv", "train_dataset": args.dataset,
            "dataset": ev, "config": config, "legacy": args.legacy}
    score_langs(args, lm, ev, pending(args, out, langs), out, add, meta)


def base(args, load) -> None:
    langs = args.langs or list(DATASETS[args.dataset].langs)
    out = result_dir(args.results_dir, args.dataset, model_key(args.model), "base_hf")
    if not pending(args, out, langs):
        return
    meta = {"model": MODELS.get(args.model, args.model), "method": "base_hf", "dataset": args.dataset,
            "legacy": args.legacy}
    score_langs(args, load(), args.dataset, pending(args, out, langs), out, None, meta)


def pending(args, out: Path, langs: list[str]) -> list[str]:
    """Languages without a result file (all with --overwrite)."""
    return [x for x in langs if args.overwrite or not (out / f"{x}.json").exists()]


def score_langs(args, lm: HFScorer, dataset: str, langs: list[str], out: Path, add: dict | None, meta: dict) -> None:
    for x in langs:
        path = out / f"{x}.json"
        ids, items = split_items(args.data_dir, dataset, "test", x, args.legacy)
        result = to_result(ids, *lm.rank(items, add, intervene_answer_first=args.legacy), meta={**meta, "lang": x})
        save_result(path, result)
        print(f"{path}: accuracy {result.accuracy:.4f}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=["base", "sweep", "test"])
    p.add_argument("--model", required=True, help=f"one of {list(MODELS)} or a Hugging Face id")
    p.add_argument("--dataset", required=True, choices=list(DATASETS),
                   help="training dataset (sweep, test: fit and dev splits); base: the test set to score")
    p.add_argument("--eval_dataset", default=None, choices=["mmmlu", "geomlama"],
                   help="test: transfer to this dataset (default: in-domain)")
    p.add_argument("--langs", nargs="+", default=None, help="base: languages to score (default: all)")
    p.add_argument("--dev_items", type=int, default=100, help="dev items per language for the configuration search")
    p.add_argument("--legacy", action="store_true",
                   help="as for the submitted paper: BMLAMA prompt + answer texts (default: cloze texts), vectors at "
                        "the first token of prompts that start with the mask (default: none)")
    p.add_argument("--data_dir", default="data")
    p.add_argument("--results_dir", default="results")
    p.add_argument("--cache_dir", default="cache", help="fitted vectors")
    p.add_argument("--overwrite", action="store_true", help="re-score languages whose result file exists")
    args = p.parse_args()
    if args.stage in ("sweep", "test") and args.dataset not in TRAINING_DATASETS:
        p.error(f"RTV is fitted on {TRAINING_DATASETS}")
    if args.eval_dataset and args.eval_dataset not in evaluations(args.dataset):
        p.error(f"no {args.dataset} -> {args.eval_dataset} setting in the paper")
    load = functools.cache(lambda: HFScorer(MODELS.get(args.model, args.model)))
    {"base": base, "sweep": sweep, "test": test}[args.stage](args, load)


if __name__ == "__main__":
    main()
