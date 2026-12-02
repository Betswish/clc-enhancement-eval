"""Cross-domain (Sec. 4.2) and GEOMLAMA (Sec. 5.1) code: option-text scoring of MMMLU (clc.textscoring), result
loading, table cells and figures (clc.report), and the table logic of experiments/2_cross_domain and 3_geomlama."""
import importlib.util
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from clc.data import Example
from clc.geomlama import PARAPHRASES
from clc.metrics import item_rankc
from clc.report import Runs, change, change_kept, draw_bars, signed
from clc.scoring import LangResult, result_dir, save_result
from clc.textscoring import (continuation_nll, continuation_requests, rank_options, score_items, split_options,
                             text_items)

ROOT = Path(__file__).resolve().parents[1]
PROMPT = "Question: Passage:\nA. not an option\nWhich one?\nA. x\nB. y y\nC. z\nD. w\nAnswer:<mask>"


class Entry:
    def __init__(self, logprob):
        self.logprob = logprob


class StubTokenizer:
    """Token ids = character codes, with a BOS id 1 unless add_special_tokens=False."""

    def __call__(self, text, add_special_tokens=True):
        return types.SimpleNamespace(input_ids=([1] if add_special_tokens else []) + [ord(c) for c in text])


def result(ranked, gold, ids=None):
    return LangResult(ids or list(range(len(ranked))), gold, ranked, [[0.0] * len(r) for r in ranked], 0.0)


def load_script(folder: str, name: str):
    """Import experiments/<folder>/<name>.py under a unique module name."""
    spec = importlib.util.spec_from_file_location(f"{folder}_{name}", ROOT / "experiments" / folder / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------- clc.textscoring
def test_split_options_takes_the_last_option_markers():
    question, options = split_options(PROMPT)
    assert question == "Question: Passage:\nA. not an option\nWhich one?"
    assert options == ["x", "y y", "z", "w"]


def test_split_options_rejects_other_layouts():
    with pytest.raises(ValueError):
        split_options("Question: q\nA. x\nB. y\nC. z\nD. w\n<mask>")  # no "\nAnswer:"
    with pytest.raises(ValueError):
        split_options("Question: q\nA. x\nB. y\nD. w\nAnswer:<mask>")  # no option C


def test_text_items_keep_gold_positions():
    items = text_items([Example(PROMPT, [" C"], [" A", " B", " C", " D"])])
    assert items == [("Question: Passage:\nA. not an option\nWhich one?\nAnswer:", ["x", "y y", "z", "w"], [2])]


def test_continuation_requests_and_nll():
    requests, lengths = continuation_requests(StubTokenizer(), [("Q:", " ab"), ("R", " c")])
    assert requests == [{"prompt_token_ids": [1, ord("Q"), ord(":"), ord(" "), ord("a"), ord("b")]},
                        {"prompt_token_ids": [1, ord("R"), ord(" "), ord("c")]}]
    assert lengths == [3, 2]  # continuation tokens only, without special tokens
    assert continuation_nll([None, {7: Entry(-1.0)}, {8: Entry(-2.0)}, {9: Entry(-4.0)}], 2) == pytest.approx(3.0)


def test_score_items_batches_in_order(monkeypatch):
    """score_items with a stub vLLM: requests in item and option order, batch_size at a time; NLL of the last n."""
    monkeypatch.setitem(sys.modules, "vllm", types.SimpleNamespace(SamplingParams=lambda **kw: kw))

    class StubLLM:
        def __init__(self):
            self.batches = []

        def get_tokenizer(self):
            return StubTokenizer()

        def generate(self, requests, params, use_tqdm=True):
            assert params == {"max_tokens": 1, "temperature": 0.0, "prompt_logprobs": 0, "detokenize": False}
            self.batches.append([r["prompt_token_ids"] for r in requests])
            # log-probability of each token = -(its position); the first token has none
            return [types.SimpleNamespace(prompt_logprobs=[None] + [{t: Entry(-float(k))} for k, t in
                                                                     enumerate(r["prompt_token_ids"][1:], 1)])
                    for r in requests]

    llm = StubLLM()
    items = [("Q", ["a", "bc"], [0]), ("RS", ["d"], [0])]
    scores = score_items(llm, items, batch_size=2)
    assert [len(b) for b in llm.batches] == [2, 1]
    # "Q" + " a" = [BOS, Q, ' ', a]: continuation positions 2, 3; " bc": positions 2, 3, 4; "RS" + " d": 3, 4
    assert scores == [[2.5, 3.0], [3.5]]


def test_rank_options_ties_duplicates_and_accuracy():
    items = [("c", ["x", "y", "y", "z"], [1]), ("c", ["x", "y"], [0, 1]), ("c", ["x", "y", "z"], [2])]
    res = rank_options([4, 7, 9], items, [[2.0, 1.0, 1.0, 3.0], [0.5, 0.1], [0.1, 0.2, 0.3]], meta={"m": 1})
    assert res.ranked == [[1, 2, 0, 3], [1, 0], [0, 1, 2]]  # ties keep the option order; duplicates keep positions
    assert res.nll[0] == [1.0, 1.0, 2.0, 3.0]
    assert res.gold == [[1], [0, 1], [2]] and res.ids == [4, 7, 9] and res.meta == {"m": 1}
    assert res.accuracy == pytest.approx((1 + 1 + 0) / 3)


# ---------------------------------------------------------------- clc.report
def test_signed_and_change_cells():
    assert signed(-0.001) == "+0.00" and signed(1.234) == "+1.23" and signed(-2.5) == "-2.50"
    assert change(np.full(40, 0.01) + np.linspace(-1e-3, 1e-3, 40)) == "+1.00†"
    assert change(np.linspace(-0.01, 0.01, 41)) == "+0.00"
    d = np.array([[0.1] * 20 + [9.0] * 20, [0.2] * 40])  # pair 0 keeps its first 20 questions only
    keep = np.array([[1] * 20 + [0] * 20, [1] * 40])
    assert change_kept(d, keep) == "+15.00†"  # mean over the pairs of each pair's mean over its kept questions


def test_runs_align_items_and_report_missing_runs(tmp_path):
    save_result(result_dir(tmp_path, "mmmlu", "qwen", "base") / "en.json", result([[0, 1], [1, 0]], [[0], [0]],
                                                                                     ids=[8, 3]))
    save_result(result_dir(tmp_path, "mmmlu", "qwen", "base") / "fr.json", result([[0, 1], [0, 1]], [[0], [1]],
                                                                                     ids=[3, 8]))
    res = Runs(tmp_path)
    run = res.get("mmmlu", "qwen", "base", ["fr"])
    assert run["fr"][1].ids == [8, 3] and run["fr"][1].gold == [[1], [0]]  # aligned to the English items
    assert res.get("mmmlu", "qwen", "dco_joint", ["fr"]) is None
    assert res.get("mmmlu", "gemma", "base", ["fr"]) is None
    assert res.get("mmmlu", "qwen", "base", ["de"]) is None


def test_draw_bars_writes_pdf_and_png(tmp_path):
    pytest.importorskip("matplotlib")
    bars = {"Baseline": [50.0, 40.0], "+ MAPO": [1.0, -0.5], "+ DCO": [3.0, 0.0]}
    data = {"Train on A, Test on B": {"CLC": dict(bars), "Acc.": dict(bars)}}
    fonts = dict(title=9, label=9, tick=8, legend=8, bar_label=6, baseline=6, model=8, base_y=-0.09, model_y=-0.2)
    draw_bars(data, ["M1", "M2"], ["+ MAPO", "+ DCO"], tmp_path / "fig" / "f.pdf", figsize=(4, 2), fonts=fonts)
    assert (tmp_path / "fig" / "f.pdf").stat().st_size > 0 and (tmp_path / "fig" / "f.png").stat().st_size > 0


# ---------------------------------------------------------------- experiments/2_cross_domain/tables.py
def test_cross_domain_language_values(tmp_path, monkeypatch):
    t = load_script("2_cross_domain", "tables")
    monkeypatch.setitem(t.TARGETS, "bmlama", ["fr"])
    ids = [5, 6]

    def save(setting, method, lang, ranked, gold, target=None):
        save_result(result_dir(tmp_path, setting, "qwen", method, target) / f"{lang}.json",
                    result(ranked, gold, ids=ids))

    save("mmmlu", "base", "en", [[0, 1], [0, 1]], [[0], [0]])  # accuracy 1.0
    save("mmmlu", "base", "fr", [[1, 0], [0, 1]], [[0], [0]])  # accuracy 0.5, RankC with en: (w2, 1)
    save("bmlama_mmmlu", "dco_bi", "en", [[1, 0], [0, 1]], [[0], [0]], target="fr")  # accuracy 0.5
    save("bmlama_mmmlu", "dco_bi", "fr", [[1, 0], [0, 1]], [[0], [0]], target="fr")  # agrees with its English
    save("bmlama_mmmlu", "incline_ffn_bi", "fr", [[0, 1], [0, 1]], [[0], [0]], target="fr")  # English: base
    res = Runs(tmp_path)
    w2 = np.exp([2, 1]) / np.exp([2, 1]).sum()
    base_clc = 100 * (w2[1] + 1) / 2
    base = t.language_values(res, "bmlama", "qwen", "base")
    assert base["en"] == (100.0, None) and base["fr"] == pytest.approx((50.0, base_clc))
    assert base["Avg."] == pytest.approx((75.0, base_clc))
    dco = t.language_values(res, "bmlama", "qwen", "dco_bi")
    assert dco["en"] == (-50.0, None) and dco["fr"] == pytest.approx((0.0, 100 - base_clc))
    assert dco["Avg."] == pytest.approx((-25.0, 100 - base_clc))
    # INCLINE (FFN): compared with its own sigma-0 run (not run yet); legacy: with base, as the submitted paper
    assert t.language_values(res, "bmlama", "qwen", "incline_ffn_bi") is None
    incline = t.language_values(Runs(tmp_path, legacy=True), "bmlama", "qwen", "incline_ffn_bi")
    assert incline["en"] == (0.0, None) and incline["fr"] == pytest.approx((50.0, 100 - base_clc))
    save("bmlama_mmmlu", "incline_ffn_bi_sigma0", "fr", [[0, 1], [1, 0]], [[0], [0]], target="fr")  # English: base
    incline = t.language_values(Runs(tmp_path), "bmlama", "qwen", "incline_ffn_bi")
    sigma0_clc = 100 * (1 + w2[1]) / 2
    assert incline["en"] == (0.0, None) and incline["fr"] == pytest.approx((50.0, 100 - sigma0_clc))
    assert t.language_values(res, "bmlama", "qwen", "rtv_joint") is None  # not run (and no base_hf)
    assert t.clc_deltas(res, "bmlama", "qwen", "dco_bi", "letter") == pytest.approx([1 - w2[1], 0.0])
    assert t.clc_deltas(res, "bmlama", "qwen", "dco_bi", "text") is None


# ---------------------------------------------------------------- experiments/3_geomlama/tables.py
def test_geomlama_changes_against_the_sigma0_reference(tmp_path, monkeypatch):
    t = load_script("3_geomlama", "tables")
    monkeypatch.setitem(t.PAIRS, "bmlama", ["zh"])
    ids = list(range(2 * PARAPHRASES))  # concepts 0 and 1, no candidate mapping for zh

    def save(setting, method, lang, ranked, gold, target=None):
        save_result(result_dir(tmp_path, setting, "qwen", method, target) / f"{lang}.json",
                    result(ranked, gold, ids=ids))

    n = len(ids)
    save("geomlama", "base", "en", [[0, 1]] * n, [[0]] * n)
    save("geomlama", "base", "zh", [[1, 0]] * n, [[1]] * n)  # divergent gold, opposite ranking
    save("bmlama_geomlama", "incline_ffn_bi_sigma0", "zh", [[1, 0]] * n, [[1]] * n, target="zh")  # no intervention
    save("bmlama_geomlama", "incline_ffn_bi", "zh", [[0, 1]] * n, [[1]] * n, target="zh")  # flips to English
    res = Runs(tmp_path)
    ref = t.reference_run(res, "bmlama", "qwen", "incline_ffn_bi")
    assert ref["zh"][0].ranked == [[0, 1]] * n and ref["zh"][1].ranked == [[1, 0]] * n
    clc, keep, acc = t.changes(res, "bmlama", "qwen", "incline_ffn_bi")
    assert keep.all() and clc.shape == (1, n)
    assert clc[0] == pytest.approx(1 - item_rankc([[0, 1]], [[1, 0]])[0])
    assert acc == pytest.approx(np.full(n, -1 / 2))  # zh loses its gold answer, English unchanged: (0 - 1) / 2
    values = t.figure2_values(res)
    assert values["bmlama", "qwen"]["Baseline"] == pytest.approx((100 * item_rankc([[0, 1]], [[1, 0]])[0], 100.0))
    assert values["bmlama", "qwen"]["incline_ffn_bi"] == pytest.approx((100 * clc[0, 0], -50.0))
    assert values["bmlama", "qwen"]["dco_bi"] is None
