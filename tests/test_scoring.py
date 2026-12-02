import pytest

from clc.data import Example
from clc.scoring import LangResult, fill, load_result, load_run, rank, result_dir, save_result


class Entry:
    def __init__(self, logprob):
        self.logprob = logprob


def test_fill_and_average_nll():
    from clc.scoring import average_nll
    assert fill("Born in <mask>.", "Madrid") == "Born in Madrid."
    assert fill("Answer:<mask>", " B") == "Answer: B"
    # the first prompt token has no log-probability (None) and is skipped
    assert average_nll([None, {11: Entry(-1.0)}, {12: Entry(-3.0)}]) == pytest.approx(2.0)
    assert average_nll([None]) == float("inf")


def test_rank_orders_by_nll_keeps_ties_and_deduplicates():
    examples = [Example("q <mask>", ["b"], ["a", "b", "c"]),
                Example("q <mask>", ["a", "c"], ["a", "b", "c"]),
                Example("q <mask>", ["x"], ["x", "y", "x", "z"])]
    scores = [{"a": 2.0, "b": 1.0, "c": 3.0},
              {"a": 1.0, "b": 1.0, "c": 0.5},  # tie between a and b keeps candidate order
              {"x": 0.7, "y": 0.9, "z": 0.1}]  # "x" listed twice: one entry at its first position
    res = rank([10, 11, 12], examples, scores)
    assert res.ids == [10, 11, 12]
    assert res.ranked == [[1, 0, 2], [2, 0, 1], [2, 0, 1]]
    assert res.gold == [[1], [0, 2], [0]]
    assert res.nll[0] == [1.0, 2.0, 3.0]
    assert res.accuracy == pytest.approx((1 + 1 + 0) / 3)


def test_aligned_reorders_items():
    r = LangResult([3, 1, 2], [[0], [1], [2]], [[0, 1], [1, 0], [0, 1]], [[1, 2], [3, 4], [5, 6]], 0.5)
    a = r.aligned([1, 2, 3])
    assert a.ids == [1, 2, 3] and a.gold == [[1], [2], [0]] and a.nll[0] == [3, 4]
    assert r.aligned([3, 1, 2]) is r
    with pytest.raises(ValueError):
        r.aligned([1, 2, 4])


def test_result_roundtrip_and_load_run(tmp_path):
    def res(gold):
        return LangResult([5, 6], [[gold], [gold]], [[0, 1], [1, 0]], [[0.1, 0.2], [0.1, 0.3]], 0.5)

    base_en = res(0)
    save_result(result_dir(tmp_path, "bmlama", "qwen", "base") / "en.json", base_en)
    assert load_result(result_dir(tmp_path, "bmlama", "qwen", "base") / "en.json") == base_en
    # joint run: one English result for all targets
    for lang in ("en", "fr", "de"):
        save_result(result_dir(tmp_path, "bmlama", "qwen", "dco_joint") / f"{lang}.json", res(1))
    run = load_run(tmp_path, "bmlama", "qwen", "dco_joint", ["fr", "de"])
    assert run["fr"][0] is run["de"][0]
    # bilingual run without en.json (English not intervened): English from the reference model
    save_result(result_dir(tmp_path, "bmlama", "qwen", "incline_ffn_bi", "fr") / "fr.json", res(1))
    run = load_run(tmp_path, "bmlama", "qwen", "incline_ffn_bi", ["fr"], ids=[6, 5])
    assert run["fr"][0].gold == [[0], [0]] and run["fr"][0].ids == [6, 5]
    # cross-domain settings take the reference of the evaluation dataset
    save_result(result_dir(tmp_path, "bmlama_mmmlu", "qwen", "incline_ffn_bi", "fr") / "fr.json", res(1))
    save_result(result_dir(tmp_path, "mmmlu", "qwen", "base") / "en.json", res(2))
    assert load_run(tmp_path, "bmlama_mmmlu", "qwen", "incline_ffn_bi", ["fr"])["fr"][0].gold == [[2], [2]]


def test_score_examples_batches_in_order(monkeypatch):
    """score_examples with a stub vLLM: batches of filled prompts in example and candidate order."""
    import sys
    import types

    from clc.scoring import score_examples

    monkeypatch.setitem(sys.modules, "vllm", types.SimpleNamespace(SamplingParams=lambda **kw: kw))

    class StubLLM:
        def __init__(self):
            self.batches = []

        def generate(self, prompts, params, use_tqdm=True):
            assert params == {"max_tokens": 1, "temperature": 0.0, "prompt_logprobs": 0, "detokenize": False}
            self.batches.append(list(prompts))
            # one scored token with log-probability -len(prompt): NLL = number of characters
            return [types.SimpleNamespace(prompt_logprobs=[None] + [{0: Entry(-len(p))}]) for p in prompts]

    llm = StubLLM()
    examples = [Example("a <mask>", ["x"], ["x", "yy"]), Example("b <mask>", ["z"], ["z", "z", "www"])]
    scores = score_examples(llm, examples, batch_size=2)
    assert llm.batches == [["a x", "a yy"], ["b z", "b z"], ["b www"]]
    assert scores == [{"x": 3.0, "yy": 4.0}, {"z": 3.0, "www": 5.0}]
