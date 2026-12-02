"""Reproduction of INCLINE (Wang et al., ACL 2025) on XCOPA with BLOOMZ-7B1-MT (Sec. 4.1, Finding 1; App. A.4,
"Reproducing INCLINE"; Table 17), ported from the official code (github.com/weixuan-wang123/INCLINE, intervention.py).
Their Table 7 (XCOPA, BLOOMZ-7B1-MT), baseline -> INCLINE: id 69.60 -> 73.40, it 58.60 -> 62.80, zh 77.40 -> 80.00 (the
XCOPA languages covered by News Commentary v16).

As in the official code:
- alignment data: 500 News Commentary v16 en-X sentence pairs (the official sample is not released; we draw a seeded
  one); odd-indexed pairs are encoded as "X en" / "en en"; pairs whose X side has more than 500 tokens are skipped;
- fitting: each layer's `mlp` output averaged over the tokens; one least-squares matrix per layer (X -> en). In BLOOM,
  the `mlp` module adds the residual stream, so this is the layer's hidden state;
- intervention: the last question token's `mlp` output at every layer is replaced by h + sigma * h W (h from the
  un-intervened forward pass); English is never intervened on;
- scoring: teacher-forced argmax over the positions of " {answer}</s>", decoded, punctuation stripped, exact match;
- full precision (the official code passes no dtype).
The official code chooses sigma on the test set; we also evaluate on the XCOPA validation split and report the test
accuracy at the validation-selected sigma.

    python experiments/1_in_domain/incline_reproduction/xcopa_bloomz.py            # GPU, about 1 hour; then Table 17
    python experiments/1_in_domain/incline_reproduction/xcopa_bloomz.py --table    # Table 17 from results.json

Downloads XCOPA (GitHub) and News Commentary v16 (statmt.org) into --data_dir; writes the token-averaged activations
(about 0.5 GB per language), per-split accuracies and results.json to --out_dir.
"""
import argparse
import gzip
import json
import os
import random
import urllib.request

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

PAPER = {"id": (69.60, 73.40), "it": (58.60, 62.80), "zh": (77.40, 80.00)}  # (baseline, INCLINE), their Table 7
# Official grid: [-1, -0.9, ..., -0.4, -0.3-0.2, -0.1, 0, ..., 1]. The missing comma turns "-0.3, -0.2" into -0.5, so
# the official sweep skips -0.3 and -0.2; we use the intended grid.
SIGMAS = [round(k / 10, 1) for k in range(-10, 11)]
PUNC = ['.</s>', '.\n', '.', ';', '!', ',', '?', '\n', '</s>', '<pad>']
XCOPA_URL = "https://raw.githubusercontent.com/cambridgeltl/xcopa/master/data/{l}/{s}.{l}.jsonl"
NC_URL = "https://data.statmt.org/news-commentary/v16/training/news-commentary-v16.en-{l}.tsv.gz"


def fetch(url: str, path: str) -> str:
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        urllib.request.urlretrieve(url, path + ".tmp")
        os.replace(path + ".tmp", path)
    return path


def xcopa_prompt(d: dict) -> str:
    """The official prompt of an XCOPA item."""
    return (f'Here is a premise: "{d["premise"]}". A: "{d["choice1"]}" B: "{d["choice2"]}" '
            f'What is the {d["question"]}? "A" or "B"?')


def load_xcopa(lang: str, split: str, data_dir: str) -> tuple[list[str], list[str]]:
    prompts, answers = [], []
    path = fetch(XCOPA_URL.format(l=lang, s=split), f"{data_dir}/xcopa/{split}.{lang}.jsonl")
    for line in open(path, encoding="utf-8"):
        d = json.loads(line)
        assert d["question"] in ("cause", "effect")  # the official code takes it from the English file; same value
        prompts.append(xcopa_prompt(d))
        answers.append("A" if int(d["label"]) == 0 else "B")
    return prompts, answers


def load_pairs(lang: str, data_dir: str, n: int, seed: int) -> list[tuple[str, str]]:
    """n seeded (en, X) pairs of News Commentary v16 (lines with two non-empty columns)."""
    pairs = []
    path = fetch(NC_URL.format(l=lang), f"{data_dir}/news_commentary/en-{lang}.tsv.gz")
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            cols = line.rstrip("\n").split("\t")
            if len(cols) == 2 and cols[0].strip() and cols[1].strip():
                pairs.append((cols[0], cols[1]))
    return random.Random(seed).sample(pairs, n)


class Bloom:
    """BLOOM in fp32 with hooks on every layer's `mlp` module, to read its output or replace it at one position."""

    def __init__(self, name: str):
        self.tok = AutoTokenizer.from_pretrained(name)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = AutoModelForCausalLM.from_pretrained(name).to(self.device).eval()  # fp32
        self.mlps = [b.mlp for b in self.model.transformer.h]
        self.patch = None  # (position, [vector per layer]) while scoring with an intervention
        self.saved = None
        for i, m in enumerate(self.mlps):
            m.register_forward_hook(self._hook(i))

    def _hook(self, i):
        def hook(module, inputs, out):
            if self.saved is not None:
                self.saved.append(out[0].float().cpu().numpy())
            if self.patch is not None:
                pos, vecs = self.patch
                out = out.clone()
                out[0, pos] = vecs[i]
            return out
        return hook

    @torch.no_grad()
    def mlp_outputs(self, text: str) -> np.ndarray:
        """[layers, tokens, d] mlp outputs of the un-intervened model."""
        self.saved = []
        self.model(torch.tensor([self.tok.encode(text)], device=self.device))
        out, self.saved = np.stack(self.saved), None
        return out

    @torch.no_grad()
    def answer(self, question: str, answer: str, vecs: np.ndarray) -> str:
        """The official trace_with_patch: argmax at the last len(" answer</s>") positions of "question answer"."""
        ntoks = len(self.tok.encode(question))
        ids = torch.tensor([self.tok.encode(f"{question} {answer}")], device=self.device)
        n_target = len(self.tok(" " + answer + "</s>")["input_ids"])
        self.patch = (ntoks - 1, torch.tensor(vecs, device=self.device))
        try:
            logits = self.model(ids).logits
        finally:
            self.patch = None
        pred = torch.argmax(logits, dim=-1)[:, -n_target:].squeeze().cpu().numpy().tolist()
        return self.tok.decode(pred, skip_special_tokens=True).strip()


def exact_match(pred: str, gold: str) -> float:
    pred = pred.strip().lower()
    for p in PUNC:
        pred = pred.replace(p, "")
    return float(pred == gold.strip().lower())


def fit(lm: Bloom, lang: str, args) -> list[np.ndarray]:
    path = f"{args.out_dir}/acts_{lang}.npz"
    if not os.path.exists(path):
        acts_x, acts_en = [], []
        for ind, (en, x) in enumerate(load_pairs(lang, args.data_dir, args.n_pairs, args.seed)):
            src = x if ind % 2 == 0 else x + " " + en
            if len(lm.tok.encode(src)) > 500:
                continue
            acts_x.append(lm.mlp_outputs(src).mean(axis=1))
            acts_en.append(lm.mlp_outputs(en if ind % 2 == 0 else en + " " + en).mean(axis=1))
        np.savez(path, x=np.stack(acts_x), en=np.stack(acts_en))
    acts = np.load(path)
    print(f"{lang}: fitting on {len(acts['x'])} pairs")
    return [np.linalg.lstsq(acts["x"][:, i], acts["en"][:, i], rcond=None)[0] for i in range(acts["x"].shape[1])]


def evaluate(lm: Bloom, lang: str, split: str, mats: list[np.ndarray], args) -> dict[str, float]:
    """{sigma: accuracy (%)} on one split."""
    path = f"{args.out_dir}/acc_{lang}_{split}.json"
    if os.path.exists(path):
        return json.load(open(path))
    prompts, answers = load_xcopa(lang, split, args.data_dir)
    hits = {s: [] for s in SIGMAS}
    for q, a in list(zip(prompts, answers))[:args.limit]:
        h = lm.mlp_outputs(q)[:, -1]  # [layers, d], last question token
        direction = np.stack([h[i] @ mats[i] for i in range(len(mats))])
        for s in SIGMAS:
            hits[s].append(exact_match(lm.answer(q, a, h + s * direction), a))
    acc = {str(s): 100 * float(np.mean(v)) for s, v in hits.items()}
    json.dump(acc, open(path, "w"), indent=1)
    return acc


def select(acc: dict[str, float]) -> str:
    """The sigma with the highest accuracy; ties go to the weaker intervention."""
    return max(acc, key=lambda s: (acc[s], -abs(float(s))))


def summarize(lang: str, acc: dict[str, dict[str, float]]) -> dict:
    sel, best = select(acc["val"]), select(acc["test"])
    return {"acc": acc, "baseline_test": acc["test"]["0.0"],
            "val_selected_sigma": float(sel), "test_at_val_selected": acc["test"][sel],
            "best_test_sigma": float(best), "best_test": acc["test"][best],
            "paper_baseline": PAPER.get(lang, (None,))[0], "paper_incline": PAPER.get(lang, (None, None))[1]}


def table(results: dict) -> str:
    """Table 17: reported (base, INCLINE) and reproduced (base, best sigma on test, validation-selected sigma)."""
    lines = ["Table 17: XCOPA test accuracy (%) of BLOOMZ-7B1-MT without and with INCLINE; reported by Wang et al. "
             "and reproduced, sigma chosen on the test set or on the validation split.",
             f"{'Lang.':<6} {'Rep. base':>9} {'Rep. INCLINE':>12} {'Base':>6} {'Best sigma':>13} {'Val. sigma':>13}"]
    gains = {"test": [], "val": []}
    for lang, r in results["langs"].items():
        rep = [f"{v:.2f}" if v is not None else "--" for v in (r["paper_baseline"], r["paper_incline"])]
        best = f"{r['best_test']:.2f} ({r['best_test_sigma']:.1f})"
        val = f"{r['test_at_val_selected']:.2f} ({r['val_selected_sigma']:.1f})"
        lines.append(f"{lang:<6} {rep[0]:>9} {rep[1]:>12} {r['baseline_test']:>6.2f} {best:>13} {val:>13}")
        gains["test"].append(r["best_test"] - r["baseline_test"])
        gains["val"].append(r["test_at_val_selected"] - r["baseline_test"])
    lines.append(f"Mean gain over the base model: {np.mean(gains['test']):+.1f} (sigma chosen on test), "
                 f"{np.mean(gains['val']):+.1f} (chosen on validation)")
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="bigscience/bloomz-7b1-mt")
    p.add_argument("--langs", nargs="+", default=["id", "it", "zh"])
    p.add_argument("--n_pairs", type=int, default=500)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--limit", type=int, default=None, help="evaluate only the first N items (pipeline check)")
    p.add_argument("--data_dir", default="data/incline_reproduction", help="downloads (XCOPA, News Commentary)")
    p.add_argument("--out_dir", default="results/incline_reproduction")
    p.add_argument("--table", action="store_true", help="only print Table 17 from <out_dir>/results.json")
    args = p.parse_args()
    if args.table:
        print(table(json.load(open(f"{args.out_dir}/results.json"))))
        return
    os.makedirs(args.out_dir, exist_ok=True)
    lm = Bloom(args.model)
    results = {"model": args.model, "n_pairs": args.n_pairs, "seed": args.seed, "limit": args.limit, "langs": {}}
    for lang in args.langs:
        mats = fit(lm, lang, args)
        acc = {split: evaluate(lm, lang, split, mats, args) for split in ("val", "test")}
        results["langs"][lang] = summarize(lang, acc)
    json.dump(results, open(f"{args.out_dir}/results.json", "w"), indent=1)
    print(table(results))


if __name__ == "__main__":
    main()
