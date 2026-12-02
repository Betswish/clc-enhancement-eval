"""INCLINE (hidden): INCLINE (Wang et al., ACL 2025) on the hidden states, i.e. the decoder-layer outputs (Sec. 3.2;
App. A.4; Tables 3, 19, 21; Figures 1 and 2). This is the representation the official code intervenes on in BLOOM,
whose `mlp` module adds the residual stream (see ffn.py for the feed-forward variant). Alignment data and intervention
as in incline_common.py:

- fit: each decoder layer's output averaged over the tokens of the 500 alignment sentences of both languages, and one
  matrix per layer, pinv(A) B in float64 (the minimum-norm least-squares solution), X -> en;
- test: the decoder-layer outputs h at the last token of the text before the answer (an un-intervened pass) give
  h + sigma * h W, which replaces every layer's output at the token before the answer while the candidates are scored.
  A GEOMLAMA prompt that starts with the mask has no token before the answer and is not intervened on; with --legacy
  its first token is replaced, as for the submitted paper (a representation of another token even at sigma 0).

Scoring with the Hugging Face scorer shared with RTV (clc.hfscoring; bf16, batched), so INCLINE (hidden) is compared
with `base_hf`, the un-intervened model under the same scorer (methods/rtv/rtv.py base).

    python methods/incline/hidden.py --model qwen --train_dataset bmlama   # in-domain, BMLAMA -> MMMLU, -> GEOMLAMA
"""
import functools

import torch

from clc.hfscoring import HFScorer, context, to_result
from clc.scoring import LangResult

from incline_common import fit_sentences, parser, run


def fit(lm: HFScorer, pairs: list[dict], x: str | None = None) -> torch.Tensor:
    """[layers, d, d] alignment matrices of one en-X pair."""
    src, tgt = fit_sentences(pairs)
    a, b = lm.layer_outputs(src, mean=True).double(), lm.layer_outputs(tgt, mean=True).double()  # [n, layers, d]
    return torch.stack([torch.linalg.pinv(a[:, i]) @ b[:, i] for i in range(lm.n_layers)]).float()


def score(lm: HFScorer, ids: list[int], items: list, matrices: torch.Tensor | None, sigmas: list[float],
          intervene_answer_first: bool = False) -> dict[float, LangResult]:
    """Ranked candidates of every item at each sigma (matrices None: no intervention). intervene_answer_first: also
    patch the first token of texts without a token before the answer (the submitted paper)."""
    h = lm.layer_outputs([context(ex.prompt) for ex in items])  # [items, layers, d]
    direction = torch.zeros_like(h) if matrices is None else torch.einsum("nld,lde->nle", h, matrices)
    return {s: to_result(ids, *lm.rank(items, patches=h + s * direction,
                                       intervene_answer_first=intervene_answer_first), meta={}) for s in sigmas}


def main():
    p = parser(__doc__, "incline_hidden_bi")
    args = p.parse_args()
    run(p, args, "incline_hidden", HFScorer, fit, functools.partial(score, intervene_answer_first=args.legacy))


if __name__ == "__main__":
    main()
