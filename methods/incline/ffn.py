"""INCLINE (FFN): INCLINE (Wang et al., ACL 2025) on each layer's feed-forward (MLP) output, as in the official code
(Sec. 3.2; App. A.4; Tables 3, 19, 21; Figures 1 and 2). The official code reads and patches each layer's `mlp`
module; in Qwen2.5, Gemma3 and Aya that is the feed-forward output alone (in BLOOM it includes the residual stream, see
hidden.py). Alignment data and intervention as in incline_common.py:

- fit: each layer's MLP output averaged over the tokens of the 500 alignment sentences of both languages (cached), and
  one matrix per layer from numpy's least squares (minimum-norm solution), X -> en;
- test: a forward pass over the text before the answer gives the MLP outputs h at its last token; every layer's MLP
  output at the token before the answer is replaced by h + sigma * h W while each candidate is scored.

Scoring (this variant's own scorer, as for the paper): full precision (fp32), one forward pass per candidate text, mean
NLL over all tokens but the first, candidates ranked by increasing NLL (clc.scoring.rank). Texts as in clc.hfscoring:
cloze prompts are filled and intervened on at the last token before the mask; prompt + answer texts (MMMLU, XCSQA, and
BMLAMA with --legacy) are prompt + candidate and intervened on at the last token of the prompt. A GEOMLAMA prompt that
starts with the mask has no token before the answer and is scored without intervention (then every sigma gives the
same scores); with --legacy its first token is replaced, as for the submitted paper.

    python methods/incline/ffn.py --model qwen --train_dataset bmlama --sigmas 0.1 0   # all settings, sigma 0.1 and 0
    python methods/incline/ffn.py --model qwen --train_dataset bmlama --datasets geomlama --sigmas 0

INCLINE (FFN) is compared with the same pipeline at sigma 0 (incline_ffn_bi_sigma0, the un-intervened model under this
scorer); English is the vLLM-scored base model's in both. The submitted paper (--legacy for the tables) compared it with
the vLLM-scored base model (results/<dataset>/<model>/base), except on GEOMLAMA (Figure 2).
"""
from pathlib import Path

import functools

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from clc.config import model_key
from clc.data import MASK
from clc.hfscoring import DEVICE, answer_position, context, decoder_layers, prefix_chars, text
from clc.scoring import LangResult, rank

from incline_common import fit_sentences, parser, run


class FFNModel:
    """A causal LM in fp32 with hooks on every layer's MLP module, to read its output or replace it at one position."""

    def __init__(self, name: str):
        self.tok = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.float32).to(DEVICE).eval()
        self.mlps = [layer.mlp for layer in decoder_layers(self.model)]
        self.saved = None  # per layer: the MLP output [tokens, d] (or [d] at the last token), while reading
        self.last = False
        self.patch = None  # (position, [layers, d]) while scoring with an intervention
        for i, mlp in enumerate(self.mlps):
            mlp.register_forward_hook(self._hook(i))

    def _hook(self, i):
        def hook(module, args, out):
            if self.saved is not None:
                self.saved.append((out[0, -1] if self.last else out[0]).detach().cpu().numpy())
            if self.patch is not None:
                pos, vectors = self.patch
                out[0, pos] = vectors[i]  # in place, as the official code
            return out
        return hook

    @torch.no_grad()
    def mlp_outputs(self, sentence: str, last: bool = False) -> list[np.ndarray]:
        """Every layer's MLP output on a sentence, [tokens, d] (last: [d] at the last token); no intervention."""
        self.saved, self.last = [], last
        try:
            self.model(self.tok.encode(sentence, return_tensors="pt").to(DEVICE))
            return self.saved
        finally:
            self.saved = None

    @torch.no_grad()
    def nll(self, scored_text: str, position: int | None, vectors: torch.Tensor) -> float:
        """Mean NLL of a text over all tokens but the first, with every layer's MLP output at `position` replaced
        (position None: no intervention)."""
        inputs = self.tok(scored_text, return_tensors="pt").to(DEVICE)
        self.patch = None if position is None else (position, vectors)
        try:
            logits = self.model(**inputs).logits[0, :-1]
        finally:
            self.patch = None
        return float(torch.nn.CrossEntropyLoss(reduction="mean")(logits, inputs["input_ids"][0, 1:]))


# ---------------------------------------------------------------- fitting
def least_squares(acts_x: np.ndarray, acts_en: np.ndarray) -> np.ndarray:
    """[layers, d, d]: per layer, the least-squares (minimum-norm) W with acts_x W ~ acts_en (acts: [n, layers, d])."""
    return np.array([np.linalg.lstsq(acts_x[:, i, :], acts_en[:, i, :], rcond=None)[0]
                     for i in range(acts_x.shape[1])])


def fit(lm: FFNModel, pairs: list[dict], cache: Path) -> np.ndarray:
    """Alignment matrices of one en-X pair, cached in `cache` with the token-averaged MLP outputs (acts_x, acts_en)."""
    path = cache / "matrices.npy"
    if path.exists():
        return np.load(path)
    cache.mkdir(parents=True, exist_ok=True)
    acts = {}
    for name, sentences in zip(("x", "en"), fit_sentences(pairs)):
        acts_path = cache / f"acts_{name}.npy"
        if not acts_path.exists():
            np.save(acts_path, np.array([[np.mean(out, axis=0) for out in lm.mlp_outputs(s)] for s in sentences]))
        acts[name] = np.load(acts_path)
    matrices = least_squares(acts["x"], acts["en"])
    np.save(path, matrices)
    return matrices


# ---------------------------------------------------------------- test
def directions(h: np.ndarray, matrices: np.ndarray) -> np.ndarray:
    """[layers, d]: h W per layer (h: [layers, d]; one (1, d) x (d, d) product per layer, as the official code)."""
    return np.array([np.dot(h[i][None, :], matrices[i])[0] for i in range(len(h))])


def patch_position(tok, prompt: str, scored_text: str, intervene_answer_first: bool = False) -> int | None:
    """Token whose MLP outputs are replaced: for cloze prompts the last token before the mask (None if there is none:
    no intervention; intervene_answer_first: the first token, as for the submitted paper), else the last token of the
    prompt tokenized alone."""
    if MASK in prompt:
        position = answer_position(tok, scored_text, prefix_chars(prompt))
        return 0 if position is None and intervene_answer_first else position
    return len(tok.encode(prompt)) - 1


def score(lm: FFNModel, ids: list[int], items: list, matrices: np.ndarray | None, sigmas: list[float],
          intervene_answer_first: bool = False) -> dict[float, LangResult]:
    """Ranked candidates of every item at each sigma (matrices None: no intervention). intervene_answer_first: also
    patch the first token of texts without a token before the answer (the submitted paper)."""
    scores = {s: [] for s in sigmas}
    for ex in items:
        h = np.array(lm.mlp_outputs(context(ex.prompt), last=True))  # [layers, d] at the last token before the answer
        d = np.zeros_like(h) if matrices is None else directions(h, matrices)
        for s in sigmas:
            vectors = torch.from_numpy(h + s * d).to(DEVICE)
            nll = {}
            for cand in ex.candidates:
                t = text(ex.prompt, cand)
                nll[cand] = lm.nll(t, patch_position(lm.tok, ex.prompt, t, intervene_answer_first), vectors)
            scores[s].append(nll)
    return {s: rank(ids, items, sc) for s, sc in scores.items()}


def main():
    p = parser(__doc__, "incline_ffn_bi")
    p.add_argument("--cache_dir", default="cache", help="token-averaged MLP outputs and alignment matrices")
    args = p.parse_args()
    cache = Path(args.cache_dir) / "incline_ffn" / args.train_dataset / model_key(args.model)
    run(p, args, "incline_ffn", FFNModel, lambda lm, pairs, x: fit(lm, pairs, cache / f"en-{x}"),
        functools.partial(score, intervene_answer_first=args.legacy))


if __name__ == "__main__":
    main()
