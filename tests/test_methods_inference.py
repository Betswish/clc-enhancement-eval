"""Inference-time methods (clc.hfscoring, methods/incline, methods/rtv, experiments/1_in_domain/incline_reproduction):
items and texts in both BMLAMA formats, intervention positions, settings, INCLINE alignment data and least squares,
the scorer's intervention hooks, RTV prompts and configuration selection, the XCOPA reproduction's helpers and
Table 17. CPU only; torch-dependent parts are skipped without torch."""
import csv
import json
import random
import sys
import types
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "methods" / "incline"), str(ROOT / "methods" / "rtv"),
                str(ROOT / "experiments" / "1_in_domain" / "incline_reproduction")]

import incline_common as ic  # noqa: E402

from clc.config import evaluations, model_key, setting_name, target_langs  # noqa: E402
from clc.data import MASK, Example, split_items  # noqa: E402
from clc.scoring import LangResult, load_result  # noqa: E402


@pytest.fixture
def hs():
    """clc.hfscoring (needs torch and transformers)."""
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    import clc.hfscoring
    return clc.hfscoring


class StubTokenizer:
    """Whitespace tokens with a BOS token (offsets (0, 0)); each token keeps its leading space, as in BPE."""

    def __call__(self, text, return_offsets_mapping=False):
        offsets, pos = [(0, 0)], 0
        for k, word in enumerate(text.split(" ")):
            offsets.append((pos - (k > 0), pos + len(word)))  # " plays" covers the space before it
            pos += len(word) + 1
        return {"input_ids": list(range(len(offsets))), "offset_mapping": offsets}

    def encode(self, text):
        return self(text)["input_ids"]


# ---------------------------------------------------------------- texts and positions
def test_text_context_prefix(hs):
    cloze, legacy = "Koke plays in <mask> position.", "Koke plays in"
    assert hs.text(cloze, "forward") == "Koke plays in forward position."
    assert hs.text(legacy, " forwardposition.") == "Koke plays in forwardposition."  # the joined legacy text
    assert hs.context(cloze) == hs.context(legacy) == "Koke plays in"
    assert hs.prefix_chars(cloze) == hs.prefix_chars(legacy) == len("Koke plays in")
    assert hs.context("Question: ...\nAnswer:<mask>") == "Question: ...\nAnswer:"
    assert hs.context("<mask> is the capital of Fiji.") == "is the capital of Fiji."  # mask first: whole prompt
    assert hs.prefix_chars("<mask> is the capital of Fiji.") == 0


def test_answer_position(hs):
    tok = StubTokenizer()
    t = "Koke plays in forward position."  # tokens: BOS, Koke, ' plays', ' in', ' forward', ' position.'
    assert hs.answer_position(tok, t, len("Koke plays in")) == 3
    assert hs.answer_position(tok, t, len("Koke plays i")) == 2  # a token crossing the boundary is not before it
    assert hs.answer_position(tok, t, 0) is None  # the answer comes first


def test_answer_position_ffn_rules():
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    import ffn
    tok = StubTokenizer()
    # prompt + answer: the last token of the prompt tokenized alone; cloze: the last token before the mask
    assert ffn.patch_position(tok, "Koke plays in", "Koke plays in forwardposition.") == 3
    assert ffn.patch_position(tok, "Koke plays in <mask> position.", "Koke plays in forward position.") == 3
    # no token before the answer: no intervention; legacy: the first token, as for the submitted paper
    assert ffn.patch_position(tok, "<mask> plays in midfield.", "Koke plays in midfield.") is None
    assert ffn.patch_position(tok, "<mask> plays in midfield.", "Koke plays in midfield.", True) == 0


def test_ffn_scores_unpatched_without_a_token_before_the_answer():
    """FFNModel.nll with position None runs the model without replacing an MLP output."""
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    import ffn
    lm = object.__new__(ffn.FFNModel)
    seen = []

    def model(input_ids):
        seen.append(lm.patch)
        return types.SimpleNamespace(logits=torch.zeros(1, input_ids.shape[1], 4))

    lm.model, lm.patch = model, None
    lm.tok = lambda text, return_tensors: transformers.BatchEncoding({"input_ids": torch.tensor([[1, 2, 3]])})
    vectors = torch.ones(2, 3)
    assert lm.nll("t", None, vectors) == lm.nll("t", 2, vectors) == pytest.approx(np.log(4))  # zero logits
    assert seen[0] is None and seen[1][0] == 2 and lm.patch is None


def test_hf_rank_skips_texts_without_a_token_before_the_answer(hs):
    """HFScorer.rank leaves texts whose mask comes first un-intervened (self.skip), or intervenes on their first token
    with intervene_answer_first."""
    import torch

    class Tok(StubTokenizer):
        pad_token_id = 0

    lm = object.__new__(hs.HFScorer)
    lm.tok, lm.capture, lm.outputs, lm.patch, lm.pos, lm.skip = Tok(), {}, None, None, None, None
    seen = []

    def model(input_ids, attention_mask):
        seen.append((lm.pos.tolist(), None if lm.skip is None else lm.skip.tolist()))
        return types.SimpleNamespace(logits=torch.zeros(*input_ids.shape, 50))

    lm.model = model
    items = [Example("<mask> plays here.", ["A"], ["A", "B"]), Example("C plays in <mask>.", ["x"], ["x", "y"])]
    lm.rank(items, add={0: torch.ones(1)})
    (pos, skip), = seen  # one batch: the four texts sorted by length ("A plays here." first)
    assert skip == [True, True, False, False] and pos[2:] == [3, 3]
    seen.clear()
    lm.rank(items, add={0: torch.ones(1)}, intervene_answer_first=True)
    assert seen == [([0, 0, 3, 3], None)] and lm.skip is None and lm.add == {}


def test_rtv_passes_the_mode_to_the_scorer(data_dir, tmp_path):
    """RTV scores texts without a token before the answer without vectors by default, at the first token with
    --legacy (test items and dev evaluation)."""
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    import rtv
    flags = []

    class LM:
        def rank(self, items, add, intervene_answer_first):
            flags.append(intervene_answer_first)
            return [[0, 1]] * len(items), [[0]] * len(items), [[0.0, 1.0]] * len(items)

    for legacy in (False, True):
        args = types.SimpleNamespace(data_dir=data_dir, legacy=legacy)
        rtv.score_langs(args, LM(), "geomlama", ["en"], tmp_path / str(legacy), {0: None}, {})
        rtv.evaluate(LM(), {"en": [Example("<mask> x", ["a"], ["a", "b"])]}, {0: None}, legacy)
    assert flags == [False, False, True, True]


def test_hooks_leave_skipped_rows_unchanged(hs):
    """The scorer's hooks add vectors / replace outputs at self.pos, except in the rows marked in self.skip (texts
    without a token before the answer, when they are not intervened on)."""
    import torch
    lm = object.__new__(hs.HFScorer)
    h = torch.arange(2 * 3 * 2, dtype=torch.float32).reshape(2, 3, 2)  # [rows, tokens, d]
    lm.pos, lm.capture, lm.outputs = torch.tensor([2, 0]), {}, None
    lm.add, lm.patch, lm.skip = {0: torch.tensor([100.0, 100.0])}, torch.full((2, 1, 2), -1.0), None
    added = lm._input_hook(0)(None, (h,), {})[0][0]
    patched = lm._output_hook(0)(None, None, (h,))[0]
    for out, value in ((added, h + 100), (patched, torch.full_like(h, -1.0))):
        assert torch.equal(out[0, 2], value[0, 2]) and torch.equal(out[1, 0], value[1, 0])  # both rows changed
    lm.skip = torch.tensor([False, True])
    added = lm._input_hook(0)(None, (h,), {})[0][0]
    patched = lm._output_hook(0)(None, None, (h,))[0]
    for out, value in ((added, h[0, 2] + 100), (patched, torch.tensor([-1.0, -1.0]))):
        assert torch.equal(out[0, 2], value)  # row 0 changed at its position
        assert torch.equal(out[1], h[1])  # row 1 untouched
    assert torch.equal(out[0, :2], h[0, :2])  # other positions untouched


# ---------------------------------------------------------------- items in both formats
def write_tsv(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        csv.writer(f, delimiter="\t").writerows(rows)


def write_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj))


@pytest.fixture
def data_dir(tmp_path):
    """BMLAMA, MMMLU and GEOMLAMA files for one language, both formats; split ids in a non-ascending order."""
    write_tsv(tmp_path / "BMLAMA17/en.tsv", [["Prompt", "Ans", "Candidate Ans"],
                                             ["A was born in <mask>.", "Rome", "Paris, Rome"],
                                             ["B plays in <mask> position.", "forward", "forward, goalkeeper"],
                                             ["C works for <mask>.", "BBC", "BBC, NBC"]])
    legacy = {0: {"Prompt": "A was born in", "Ans": " Rome.", "Candidate Ans": "[' Paris.', ' Rome.']"},
              1: {"Prompt": "B plays in", "Ans": " forwardposition.",
                  "Candidate Ans": "[' forwardposition.', ' goalkeeperposition.']"},
              2: {"Prompt": "C works for", "Ans": " BBC.", "Candidate Ans": "[' BBC.', ' NBC.']"}}
    write_json(tmp_path / "splits/bmlama/ids.json", {"test": [2, 1], "dev": [0], "fit": [0]})
    for split, ids in {"test": [2, 1], "dev": [0], "fit": [0]}.items():
        write_json(tmp_path / f"splits/bmlama/{split}/en.json", [legacy[i] for i in ids])
    write_tsv(tmp_path / "MMMLU/en.tsv", [["Prompt", "Ans", "Candidate Ans"],
                                          ["Q1\nA. x\nB. y\nAnswer:<mask>", " B", "[' A', ' B']"]])
    write_json(tmp_path / "splits/mmmlu/ids.json", {"test": [0], "dev": [], "fit": []})
    write_json(tmp_path / "splits/mmmlu/test/en.json",
               [{"Prompt": "Q1\nA. x\nB. y\nAnswer:", "Ans": " B", "Candidate Ans": "[' A', ' B']"}])
    write_tsv(tmp_path / "GEOMLAMA/en.tsv", [["Prompt", "Ans", "Candidate Ans"],
                                             ["People drive on the <mask> side.", "['right']", "['right', 'left']"],
                                             ["<mask> is the usual color.", "['white', 'red']", "['red', 'white']"]])
    return tmp_path


def test_split_items_bmlama_formats(data_dir):
    ids, items = split_items(data_dir, "bmlama", "test", "en")  # default: cloze texts, split-file order
    assert ids == [2, 1] and all(MASK in ex.prompt for ex in items)
    assert [ex.prompt.replace(MASK, c) for ex in items[1:] for c in ex.candidates] == [
        "B plays in forward position.", "B plays in goalkeeper position."]
    ids_l, items_l = split_items(data_dir, "bmlama", "test", "en", legacy_bmlama_format=True)
    assert ids_l == ids and all(MASK not in ex.prompt for ex in items_l)
    assert [ex.prompt + c for ex in items_l[1:] for c in ex.candidates] == [
        "B plays in forwardposition.", "B plays in goalkeeperposition."]
    # same items, prefixes and gold positions in both formats
    for a, b in zip(items, items_l):
        assert a.prompt.split(MASK)[0].rstrip() == b.prompt
        assert a.candidates.index(a.gold_answers[0]) == b.candidates.index(b.gold_answers[0])
    assert split_items(data_dir, "bmlama", "fit", "en")[1][0].prompt == "A was born in <mask>."


def test_split_items_mmmlu_and_geomlama(data_dir):
    for legacy in (False, True):  # MMMLU: the split files in both modes
        ids, items = split_items(data_dir, "mmmlu", "test", "en", legacy)
        assert ids == [0] and items == [Example("Q1\nA. x\nB. y\nAnswer:", [" B"], [" A", " B"])]
        ids, items = split_items(data_dir, "geomlama", "test", "en", legacy)  # all items, cloze
        assert ids == [0, 1] and items[1].gold_answers == ["white", "red"] and MASK in items[1].prompt


def test_hf_texts_of_split_items(data_dir, hs):
    ids, items = split_items(data_dir, "mmmlu", "test", "en")
    assert hs.text(items[0].prompt, " B") == "Q1\nA. x\nB. y\nAnswer: B"
    _, items = split_items(data_dir, "bmlama", "test", "en")
    assert [hs.text(items[1].prompt, c) for c in items[1].candidates] == ["B plays in forward position.",
                                                                          "B plays in goalkeeper position."]


def test_ranking_keeps_duplicates_and_ties(hs):
    items = [Example("q", ["b"], ["a", "b", "b"]), Example("q", ["x", "y"], ["x", "y", "z"])]
    ranked, gold, nll = hs.ranking([[2.0, 1.0, 1.0], [0.5, 0.7, 0.1]], items)
    assert ranked == [[1, 2, 0], [2, 0, 1]] and gold == [[1], [0, 1]] and nll[0] == [1.0, 1.0, 2.0]
    r = hs.to_result([7, 3], ranked, gold, nll, {"m": 1})
    assert r.ids == [7, 3] and r.accuracy == pytest.approx((1 + 0.5) / 2) and r.meta == {"m": 1}


# ---------------------------------------------------------------- settings
def test_settings():
    assert evaluations("bmlama") == ["bmlama", "mmmlu", "geomlama"]
    assert evaluations("mmmlu") == ["mmmlu", "geomlama"]
    assert setting_name("bmlama", "bmlama") == "bmlama" and setting_name("xcsqa", "mmmlu") == "xcsqa_mmmlu"
    in_domain = target_langs("bmlama", "bmlama")
    assert in_domain[:3] == ["fr", "nl", "es"] and len(in_domain) == 16
    assert target_langs("bmlama", "mmmlu") == ["fr", "es", "ar", "ja", "zh", "ko"]
    assert target_langs("xcsqa", "geomlama") == ["zh", "hi", "sw"]
    assert model_key("qwen") == "qwen" and model_key("org/model") == "org-model"
    runs = ic.runs_by_target("bmlama", ["bmlama", "mmmlu", "geomlama"])
    assert runs["zh"] == [("bmlama", "bmlama"), ("bmlama_mmmlu", "mmmlu"), ("bmlama_geomlama", "geomlama")]
    assert runs["fa"] == [("bmlama", "bmlama"), ("bmlama_geomlama", "geomlama")]
    assert runs["nl"] == [("bmlama", "bmlama")]
    assert ic.method_name("incline_ffn_bi", 0.1) == "incline_ffn_bi"
    assert ic.method_name("incline_ffn_bi", 0.0) == "incline_ffn_bi_sigma0"
    assert ic.method_name("incline_hidden_bi", -0.5) == "incline_hidden_bi_sigma-0.5"


def test_incline_runs_score_only_missing_strengths(tmp_path):
    """incline_common.run fits a pair only when a strength other than 0 is missing and scores the missing ones."""
    write_json(tmp_path / "splits/xcsqa/ids.json", {"test": [5]})
    write_json(tmp_path / "splits/xcsqa/test/zh.json",
               [{"Prompt": "Q\nAnswer:", "Ans": " A", "Candidate Ans": "[' A', ' B']"}])
    write_json(tmp_path / "pairs/xcsqa/en-zh.json", [{"prompt_1": "e", "prompt_2": "z"}])
    calls = []

    def fit(lm, pairs, x):
        calls.append(("fit", x))
        return "W"

    def score(lm, ids, items, matrices, sigmas):
        calls.append(("score", matrices, list(sigmas)))
        return {s: LangResult(ids, [[0]], [[0, 1]], [[0.0, 1.0]], 1.0) for s in sigmas}

    p = ic.parser("doc", "incline_ffn_bi")
    args = p.parse_args(["--model", "org/m", "--train_dataset", "xcsqa", "--datasets", "xcsqa", "--targets", "zh",
                         "--sigmas", "0.1", "0", "--data_dir", str(tmp_path), "--results_dir", str(tmp_path / "res")])
    ic.run(p, args, "incline_ffn", lambda name: "lm", fit, score)
    assert calls == [("fit", "zh"), ("score", "W", [0.1, 0.0])]
    out = tmp_path / "res/xcsqa/org-m"
    meta = load_result(out / "incline_ffn_bi_sigma0/en-zh/zh.json").meta
    assert meta["sigma"] == 0.0 and meta["legacy"] is False and (out / "incline_ffn_bi/en-zh/zh.json").exists()
    assert not (out / "incline_ffn_bi/en-zh/en.json").exists()  # English is never intervened on
    (out / "incline_ffn_bi_sigma0/en-zh/zh.json").unlink()
    calls.clear()
    ic.run(p, args, "incline_ffn", lambda name: "lm", fit, score)
    assert calls == [("score", None, [0.0])]  # only sigma 0 is missing: no fit
    calls.clear()
    ic.run(p, args, "incline_ffn", lambda name: "lm", fit, score)
    assert calls == []


# ---------------------------------------------------------------- INCLINE alignment
def test_fit_sentences():
    pairs = [{"prompt_1": f"en{i}", "prompt_2": f"x{i}"} for i in range(4)]
    assert ic.fit_sentences(pairs) == (["x0", "x1 en1", "x2", "x3 en3"], ["en0", "en1 en1", "en2", "en3 en3"])
    assert ic.fit_sentences(pairs, n=1) == (["x0"], ["en0"])


def test_least_squares_and_directions():
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    import ffn
    rng = np.random.default_rng(0)
    w = rng.normal(size=(2, 4, 4)).astype(np.float32)
    a = rng.normal(size=(30, 2, 4)).astype(np.float32)  # overdetermined: recovers W
    b = np.einsum("nld,lde->nle", a, w)
    m = ffn.least_squares(a, b)
    assert m.shape == (2, 4, 4) and m.dtype == np.float32 and np.allclose(m, w, atol=1e-4)
    small = a[:3]  # underdetermined: the minimum-norm solution
    m = ffn.least_squares(small, b[:3])
    assert np.allclose(m[1], np.linalg.pinv(small[:, 1]) @ b[:3, 1], atol=1e-4)
    h = rng.normal(size=(2, 4)).astype(np.float32)
    d = ffn.directions(h, w)
    assert np.allclose(d, np.einsum("ld,lde->le", h, w), atol=1e-5)
    assert np.array_equal(h + 0.0 * d, h)  # sigma 0 = no intervention


def test_hidden_fit_is_minimum_norm_least_squares():
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    import hidden

    class StubLM:
        n_layers = 2

        def layer_outputs(self, sentences, mean=False):
            assert mean
            g = torch.Generator().manual_seed(sum(map(ord, "".join(sentences))))  # differs per language
            return torch.randn(len(sentences), 2, 3, generator=g)

    pairs = [{"prompt_1": f"en{i}", "prompt_2": f"xx{i}"} for i in range(6)]
    mats = hidden.fit(StubLM(), pairs)
    src, tgt = ic.fit_sentences(pairs)
    a, b = StubLM().layer_outputs(src, mean=True).double(), StubLM().layer_outputs(tgt, mean=True).double()
    assert mats.shape == (2, 3, 3) and mats.dtype == torch.float32
    lstsq = np.linalg.lstsq(a[:, 0].numpy(), b[:, 0].numpy(), rcond=None)[0]
    assert np.allclose(mats[0].numpy(), lstsq, atol=1e-5)


# ---------------------------------------------------------------- RTV
def test_rtv_prompts():
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    import rtv
    fit = [Example(f"S{i} was born in <mask>.", [f"city{i}"], [f"city{i}", "x"]) for i in range(7)]
    prompts = rtv.icl_prompts(fit, random.Random(0), n=2)
    rng = random.Random(0)
    for i, p in enumerate(prompts):
        demos = rng.sample([j for j in range(7) if j != i], rtv.N_SHOTS)
        assert p == "\n\n".join(f"S{j} was born in city{j}." for j in demos) + f"\n\nS{i} was born in"
    mc = "Question: Q\nA. Paris\nB. Rome\nAnswer:"
    assert rtv.english_answer(mc, " B") == "Rome"
    assert rtv.english_answer("A was born in", " Madrid.") == rtv.english_answer("A was born in <mask>.", "Madrid") \
        == "Madrid"
    trans, task = rtv.translation_prompts({"en": fit[:1], "fr": [Example("T est né à <mask>.", ["x"], ["x"])]},
                                          ["en", "fr"])
    assert trans == ["Translate a word from English to french. Word: 'city0'. Translated: '"]
    assert task == ["T est né à"]


def test_rtv_layers_and_selection():
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    import rtv
    # 75-93% of the depth; Table 16's translation layers lie in these ranges (Qwen 23; Gemma 30, 32; Aya 30)
    assert rtv.translation_layers(28) == list(range(21, 27))
    assert rtv.translation_layers(34) == list(range(26, 33))
    assert rtv.translation_layers(32) == list(range(24, 31))
    scores = {(layer, s): 10.0 for s in rtv.SCALES for layer in rtv.RECALL_LAYERS}
    scores[(4, 1)] = scores[(2, 3)] = scores[(1, 3)] = 12.0  # ties: smaller scale first, then shallower layer
    assert rtv.best_recall(scores) == (4, 1)
    scores[(4, 1)] = 11.0
    assert rtv.best_recall(scores) == (1, 3)


# ---------------------------------------------------------------- INCLINE reproduction (Table 17)
def test_xcopa_helpers_and_table17():
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    import xcopa_bloomz as xb
    assert len(xb.SIGMAS) == 21 and xb.SIGMAS[7:9] == [-0.3, -0.2] and 0.0 in xb.SIGMAS
    assert xb.exact_match(" A.</s>", "A") == 1.0 and xb.exact_match("b", "B") == 1.0 and xb.exact_match("C", "A") == 0
    assert xb.select({"-0.1": 60.0, "0.0": 58.0, "0.1": 60.0, "0.3": 59.0}) == "-0.1"  # first of the weakest
    assert xb.select({"0.0": 58.0, "0.4": 60.0, "0.3": 60.0}) == "0.3"
    assert xb.xcopa_prompt({"premise": "P", "choice1": "x", "choice2": "y", "question": "cause"}) == \
        'Here is a premise: "P". A: "x" B: "y" What is the cause? "A" or "B"?'
    # the paper's Table 17 from the reproduction's results (per-sigma accuracies trimmed to the selected ones)
    acc = {"id": ({"0.0": 66.0, "0.4": 78.0}, {"0.0": 69.39999999999999, "0.3": 73.2, "0.4": 71.6}),
           "it": ({"0.0": 60.0, "0.3": 59.0}, {"0.0": 58.8, "0.3": 60.6}),
           "zh": ({"0.0": 75.0, "0.3": 80.0}, {"0.0": 77.4, "0.2": 80.0, "0.3": 79.2})}
    results = {"langs": {lang: xb.summarize(lang, {"val": v, "test": t}) for lang, (v, t) in acc.items()}}
    lines = xb.table(results).splitlines()
    assert lines[2].split() == ["id", "69.60", "73.40", "69.40", "73.20", "(0.3)", "71.60", "(0.4)"]
    assert lines[3].split() == ["it", "58.60", "62.80", "58.80", "60.60", "(0.3)", "58.80", "(0.0)"]
    assert lines[4].split() == ["zh", "77.40", "80.00", "77.40", "80.00", "(0.2)", "79.20", "(0.3)"]
    assert "+2.7 (sigma chosen on test), +1.3 (chosen on validation)" in lines[5]


def test_table16_cells(tmp_path):
    import table16
    path = tmp_path / "config.json"
    assert table16.cell(path) == "--"
    path.write_text(json.dumps({"recall_layer": 2, "recall_scale": 1, "translation_layer": 23}))
    assert table16.cell(path) == "2 / 1 / 23"
    path.write_text(json.dumps({"recall_layer": 4, "recall_scale": 1, "translation_layer": None}))
    assert table16.cell(path) == "4 / 1 / --"
