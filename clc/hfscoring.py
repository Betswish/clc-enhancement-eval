"""Hugging Face scorer of the inference-time methods (Sec. 3.2; App. A.4), shared by RTV, INCLINE (hidden) and their
un-intervened reference `base_hf`; INCLINE (FFN) uses its texts and intervention positions with its own scorer.

Texts (items from clc.data.split_items): a cloze prompt is scored with the candidate in its mask, a prompt + answer
prompt is followed by the candidate (text()). Interventions act at the token before the answer: the last prompt
token, or for cloze prompts the last token that ends before the mask (answer_position()); they are computed from the
text before the answer (context()). A cloze prompt that starts with the mask has no token before the answer
(GEOMLAMA only: 38 of the 625 prompts): such texts are scored without intervention by default; the submitted paper
(--legacy of the methods) intervened on their first token.

Scoring: a candidate's text is scored by its mean negative log-likelihood over all tokens but the first (bf16,
right-padded batches of about 8,000 tokens, sorted by length); candidates are ranked by increasing NLL (stable, every
candidate position kept; ranking()). When every candidate adds exactly one token to a prompt + answer prompt (option
letters), one pass over the prompt gives all candidates' scores (the same mean NLL as one pass per candidate).
Vectors can be added to a decoder layer's input (RTV), and a layer's output can be read or replaced (INCLINE hidden).
"""
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from .data import MASK, Example
from .metrics import accuracy
from .scoring import LangResult, fill

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
TOKENS_PER_BATCH = 8000  # estimated from characters (an underestimate for CJK scripts)


# ---------------------------------------------------------------- texts and intervention positions
def text(prompt: str, candidate: str) -> str:
    """The scored text: the cloze prompt with the candidate in its mask, or prompt + candidate."""
    return fill(prompt, candidate) if MASK in prompt else prompt + candidate


def context(prompt: str) -> str:
    """The text before the answer: the prompt, or for cloze prompts the text before the mask (the whole prompt without
    the mask if the mask comes first)."""
    if MASK not in prompt:
        return prompt
    return prompt.split(MASK)[0].rstrip() or prompt.replace(MASK, "").strip()


def prefix_chars(prompt: str) -> int:
    """Characters before the answer in a scored text (the mask's position, trailing spaces excluded)."""
    return len(prompt.split(MASK)[0].rstrip())


def answer_position(tokenizer, scored_text: str, n_chars: int) -> int | None:
    """Index of the last token that ends within the first n_chars characters, i.e. the token before the answer;
    None if there is none (e.g. a mask at the start)."""
    offsets = tokenizer(scored_text, return_offsets_mapping=True)["offset_mapping"]
    inside = [i for i, (s, e) in enumerate(offsets) if s < e <= n_chars]
    return inside[-1] if inside else None


# ---------------------------------------------------------------- results
def ranking(scores: list[list[float]], items: list[Example]) -> tuple[list, list, list]:
    """(ranked, gold, nll) of every item: candidate positions by increasing NLL (stable; a candidate listed twice keeps
    both positions), the first position of each gold answer, and the sorted NLLs."""
    ranked = [[int(i) for i in np.argsort(s, kind="stable")] for s in scores]
    gold = [[ex.candidates.index(g) for g in ex.gold_answers] for ex in items]
    return ranked, gold, [sorted(s) for s in scores]


def to_result(ids: list[int], ranked: list, gold: list, nll: list, meta: dict) -> LangResult:
    return LangResult(list(ids), gold, ranked, nll, accuracy(ranked, gold), meta)


# ---------------------------------------------------------------- scorer
def batches(xs, length):
    """Batches of roughly TOKENS_PER_BATCH tokens (length estimates an element's tokens from its characters)."""
    batch, width = [], 0
    for x in xs:
        width = max(width, length(x) + 8)
        if batch and width * (len(batch) + 1) > TOKENS_PER_BATCH:
            yield batch
            batch, width = [], length(x) + 8
        batch.append(x)
    if batch:
        yield batch


class HFScorer:
    """A causal LM (bf16) with hooks on its decoder layers for adding vectors to a layer's input, replacing a layer's
    output, or reading either, at one position per sequence (self.pos; rows in self.skip are left unchanged)."""

    def __init__(self, name: str):
        self.tok = AutoTokenizer.from_pretrained(name)
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.bfloat16).to(DEVICE).eval()
        self.layers = decoder_layers(self.model)
        self.n_layers = len(self.layers)
        self.add = {}  # layer -> vector added to the layer input at self.pos
        self.capture = {}  # layer -> captured layer inputs at self.pos (summed over each batch)
        self.pos = None
        self.skip = None  # [rows] bool: sequences without intervention (None: none skipped)
        self.patch = None  # [rows, layers, d]: replaces every layer's output at self.pos (INCLINE hidden)
        self.outputs = None  # [{layer: [rows, d]}]: layer outputs at self.pos, when reading them
        for i, layer in enumerate(self.layers):
            layer.register_forward_pre_hook(self._input_hook(i), with_kwargs=True)
            layer.register_forward_hook(self._output_hook(i))

    def _targets(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Rows of the batch to intervene on and their positions."""
        rows = torch.arange(h.shape[0], device=h.device)
        if self.skip is not None:
            rows = rows[~self.skip.to(h.device)]
        return rows, self.pos[rows]

    def _input_hook(self, i):
        def hook(module, args, kwargs):
            if i not in self.add and i not in self.capture:
                return None
            h = args[0] if args else kwargs["hidden_states"]
            if i in self.add:
                rows, pos = self._targets(h)
                h = h.clone()
                h[rows, pos] += self.add[i].to(h.dtype)
            if i in self.capture:
                rows = torch.arange(h.shape[0], device=h.device)
                self.capture[i].append(h[rows, self.pos].float().sum(0))
            if args:
                return (h,) + tuple(args[1:]), kwargs
            kwargs["hidden_states"] = h
            return args, kwargs
        return hook

    def _output_hook(self, i):
        def hook(module, args, out):
            if self.patch is None and self.outputs is None:
                return None
            h = out[0] if isinstance(out, tuple) else out
            if self.outputs is not None:
                rows = torch.arange(h.shape[0], device=h.device)
                self.outputs[-1][i] = h[rows, self.pos].float()
            if self.patch is not None:
                rows, pos = self._targets(h)
                h = h.clone()
                h[rows, pos] = self.patch[rows, i].to(h.dtype)
                return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h
            return None
        return hook

    def encode(self, texts: list[str]):
        """Right-padded token ids, attention mask and lengths."""
        ids = [self.tok(t)["input_ids"] for t in texts]
        width = max(map(len, ids))
        pad = self.tok.pad_token_id
        x = torch.tensor([s + [pad] * (width - len(s)) for s in ids], device=DEVICE)
        mask = torch.tensor([[1] * len(s) + [0] * (width - len(s)) for s in ids], device=DEVICE)
        return x, mask, [len(s) for s in ids]

    @torch.no_grad()
    def layer_outputs(self, prompts: list[str], mean: bool = False) -> torch.Tensor:
        """[prompts, layers, d] output of every decoder layer at the last token (mean=True: averaged over tokens)."""
        res = [None] * len(prompts)
        order = sorted(range(len(prompts)), key=lambda j: len(prompts[j]))
        for batch in batches(order, lambda j: len(prompts[j]) // 2):
            x, mask, lens = self.encode([prompts[j] for j in batch])
            if mean:  # capture all positions, average under the mask
                full = {}
                hooks = [layer.register_forward_hook(
                    lambda m, a, o, i=i: full.__setitem__(i, (o[0] if isinstance(o, tuple) else o).float()))
                    for i, layer in enumerate(self.layers)]
                try:
                    self.model(input_ids=x, attention_mask=mask)
                finally:
                    for h in hooks:
                        h.remove()
                m = mask.unsqueeze(-1).float()
                states = torch.stack([(full[i] * m).sum(1) / m.sum(1) for i in range(self.n_layers)], 1)
            else:
                self.pos, self.outputs = torch.tensor(lens, device=DEVICE) - 1, [{}]
                self.model(input_ids=x, attention_mask=mask)
                states = torch.stack([self.outputs[-1][i] for i in range(self.n_layers)], 1)
                self.pos, self.outputs = None, None
            for b, j in enumerate(batch):
                res[j] = states[b]
        return torch.stack(res)

    @torch.no_grad()
    def mean_states(self, prompts: list[str], layers: list[int], add: dict | None = None) -> dict:
        """{layer: mean input of the layer at the last prompt token}, optionally with vectors added (add)."""
        self.add, self.capture, self.skip = dict(add or {}), {layer: [] for layer in layers}, None
        for batch in batches(prompts, lambda p: len(p) // 2):
            x, mask, lens = self.encode(batch)
            self.pos = torch.tensor(lens, device=DEVICE) - 1
            self.model(input_ids=x, attention_mask=mask)
        out = {layer: torch.stack(v).sum(0) / len(prompts) for layer, v in self.capture.items()}
        self.add, self.capture, self.pos = {}, {}, None
        return out

    @torch.no_grad()
    def rank(self, items: list[Example], add: dict | None = None, patches: torch.Tensor | None = None,
             intervene_answer_first: bool = False):
        """Rank every item's candidates (see ranking()), with vectors added to layer inputs at the token before the
        answer (add: layer -> vector) or every layer's output there replaced (patches: [items, layers, d]).

        Texts without a token before the answer (a cloze prompt that starts with the mask) are scored without
        intervention; intervene_answer_first: intervene on their first token instead, as for the submitted paper.
        """
        self.add, self.skip = dict(add or {}), None
        scores = [[0.0] * len(ex.candidates) for ex in items]
        seqs, single = [], []  # seqs: (item, candidate, text, intervention position); single: one-token candidates
        for k, ex in enumerate(items):
            prompt, cands = ex.prompt, ex.candidates
            if MASK not in prompt:
                ids = self.tok(prompt)["input_ids"]
                ext = [self.tok(prompt + c)["input_ids"] for c in cands]
                if all(len(e) == len(ids) + 1 and e[:-1] == ids for e in ext):
                    single.append((k, prompt, [e[-1] for e in ext]))
                    continue
            for c, cand in enumerate(cands):
                t = text(prompt, cand)
                pos = answer_position(self.tok, t, prefix_chars(prompt))
                seqs.append((k, c, t, 0 if pos is None and intervene_answer_first else pos))
        for batch in batches(sorted(single, key=lambda s: len(s[1])), lambda s: len(s[1]) // 2):
            x, mask, lens = self.encode([s[1] for s in batch])
            self.pos = torch.tensor(lens, device=DEVICE) - 1
            self.patch = None if patches is None else torch.stack([patches[s[0]] for s in batch])
            logits = self.model(input_ids=x, attention_mask=mask).logits
            for b, (k, _, cand_ids) in enumerate(batch):
                n = lens[b]
                prompt_nll = F.cross_entropy(logits[b, :n - 1].float(), x[b, 1:n], reduction="sum") if n > 1 else 0.0
                cand_nll = -torch.log_softmax(logits[b, n - 1].float(), -1)[cand_ids]
                scores[k] = ((prompt_nll + cand_nll) / n).tolist()
        order = sorted(range(len(seqs)), key=lambda j: len(seqs[j][2]))
        for batch in batches(order, lambda j: len(seqs[j][2]) // 2):
            x, mask, lens = self.encode([seqs[j][2] for j in batch])
            positions = [seqs[j][3] for j in batch]
            self.pos = torch.tensor([0 if p is None else p for p in positions], device=DEVICE)
            self.skip = torch.tensor([p is None for p in positions], device=DEVICE) if None in positions else None
            self.patch = None if patches is None else torch.stack([patches[seqs[j][0]] for j in batch])
            logits = self.model(input_ids=x, attention_mask=mask).logits
            for b, j in enumerate(batch):
                k, c = seqs[j][:2]
                scores[k][c] = F.cross_entropy(logits[b, :lens[b] - 1].float(), x[b, 1:lens[b]]).item()
        self.add, self.pos, self.skip, self.patch = {}, None, None, None
        return ranking(scores, items)


def decoder_layers(model) -> torch.nn.ModuleList:
    """The decoder layers of a causal LM ("...layers"; BLOOM: "transformer.h")."""
    n = model.config.get_text_config().num_hidden_layers
    return next(m for name, m in model.named_modules()
                if isinstance(m, torch.nn.ModuleList) and len(m) == n and name.endswith(("layers", ".h")))
