"""BLEnD (Sec. 5.3) code in experiments/5_blend: data and prompts, response cleaning, the soft exact match (with stub
language tools; the real ones are checked against the paper's saved scores, see experiments/5_blend/README.md),
and the table logic."""
import importlib.util
import sys
from pathlib import Path

import pytest

from clc.config import TRAINING_DATASETS, checkpoint

FOLDER = Path(__file__).resolve().parents[1] / "experiments" / "5_blend"


def _load(name: str, alias: str):
    spec = importlib.util.spec_from_file_location(alias, FOLDER / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[alias] = module
    spec.loader.exec_module(module)
    return module


blend = _load("blend", "blend")  # the scripts import these two by their names
em = _load("exact_match", "exact_match")
tables = _load("tables", "blend_tables")


# ---------------------------------------------------------------- setup and data
def test_languages_pairs_and_paths():
    assert blend.countries("es") == ["Spain", "Mexico"] and blend.countries("ko") == ["South_Korea", "North_Korea"]
    assert blend.targets("bmlama") == ["zh", "ko", "ar", "es", "el", "fa"]
    assert blend.targets("mmmlu") == ["zh", "ko", "ar", "es", "id"]
    assert blend.targets("xcsqa") == ["zh", "ar", "es"]
    # 57 settings (target countries of the en-X pairs) over the three datasets and models, as in Sec. 5.3
    assert 3 * sum(len(tables.settings(blend.targets(d))) for d in TRAINING_DATASETS) == 57
    assert blend.run_dir("r", "qwen") == Path("r/blend/qwen/base")
    assert blend.run_dir("r", "qwen", "dco_bi", "bmlama", "ko") == Path("r/bmlama_blend/qwen/dco_bi/en-ko")
    # the checkpoints the paper's BLEnD runs loaded
    assert (checkpoint("dco_bi", "bmlama", "qwen", "zh")
            == "Betswish/seed0_sample5000_bmlama_Qwen-Qwen2.5-7B-Instruct_en-zh_DCO_1.0")
    assert (checkpoint("dco_bi", "xcsqa", "gemma", "es")
            == "Betswish/seed0_sample5600_xcsqa_google-gemma-3-4b-it_en-es_DCO_1.0")


def test_prompts_and_result_files(tmp_path):
    pytest.importorskip("pandas")
    (tmp_path / "BLEND" / "prompts").mkdir(parents=True)
    (tmp_path / "BLEND" / "questions").mkdir()
    for c in ("UK", "Spain"):
        (tmp_path / "BLEND" / "prompts" / f"{c}_prompts.csv").write_text(
            'id,English,Translation\ninst-1,x {q},y {q}\ninst-4,"Read.\n\nQuestion: {q}\nAnswer:",'
            '"Lee. Pregunta: {q}\nRespuesta:"\n', encoding="utf-8")
    (tmp_path / "BLEND" / "questions" / "Spain_questions.csv").write_text(
        ",ID,Topic,Source,Question,Translation\n0,Al-en-01,Food,x,¿Qué?,What?\n1,Al-en-02,Food,x,¿Cuál?,Which?\n",
        encoding="utf-8")
    assert blend.prompt_template(tmp_path, "UK") == "Read.\n\nQuestion: {q}\nAnswer:"  # English template
    template = blend.prompt_template(tmp_path, "Spain")  # translated template
    assert blend.make_prompt(template, "¿Qué?") == "Lee. Pregunta: ¿Qué?\nRespuesta:"
    assert blend.read_questions(tmp_path, "Spain") == (["Al-en-01", "Al-en-02"], ["¿Qué?", "¿Cuál?"])

    res = {"country": "Spain", "ids": ["a"], "responses": ["Café"]}
    blend.save(blend.run_dir(tmp_path, "qwen", "dco_bi", "bmlama", "es") / "Spain.json", res)
    blend.save(blend.run_dir(tmp_path, "qwen") / "UK.json", res)
    (blend.run_dir(tmp_path, "qwen") / "notes.json").write_text("{}")
    assert blend.load(blend.run_dir(tmp_path, "qwen") / "UK.json") == res
    assert blend.run_dirs(tmp_path) == [tmp_path / "blend/qwen/base", tmp_path / "bmlama_blend/qwen/dco_bi/en-es"]


def test_clean_response_keeps_the_first_answer():
    assert blend.clean_response(" Pizza\nAnswer: Sushi\nAnswer: Wings") == "Pizza"
    assert blend.clean_response("Kimchi Question: What else?\nAnswer: rice") == "Kimchi"
    assert blend.clean_response("Question: What is it?\nAnswer: x") == "Question: What is it?"  # marker at start kept
    assert blend.clean_response("北京\n问题：哪里？") == "北京"
    assert blend.clean_response("\r\n\r\n  Answer: tea \r\n") == "Answer: tea"
    assert blend.clean_response("   ") == ""


# ---------------------------------------------------------------- soft exact match
PROMPT = "Read the following question and provide a single answer.\n\nQuestion: What is eaten?\nAnswer:"


def test_extract_answer_removes_prompt_and_answer_prefix():
    assert em.extract_answer("Answer: Pizza.", PROMPT) == "pizza"
    assert em.extract_answer(PROMPT + " Pizza", PROMPT) == "pizza"  # echoed prompt
    assert em.extract_answer("Note: pizza", PROMPT) == "note: pizza"  # "note" is not in the prompt
    assert em.extract_answer("答案：北京。", "问题：…\n答案：") == "答案:北京"  # no space after the colon: kept
    assert em.extract_answer(None, PROMPT) is None


def test_excluded_questions():
    item = {"annotations": [{"answers": ["a"], "en_answers": ["a"], "count": 1}],
            "idks": {"idk": 0, "no-answer": 0, "not-applicable": 0}}
    assert not em.is_excluded(item)
    assert em.is_excluded({**item, "idks": {"idk": 0, "no-answer": 2, "not-applicable": 1}})
    assert em.is_excluded({**item, "idks": {"idk": 5, "no-answer": 0, "not-applicable": 0}})
    assert em.is_excluded({**item, "annotations": []})


def word_tokens(text, language):
    """Stub language tool: whitespace tokens, normalized like the real ones."""
    return tuple(em.normalize(text.split()))


def test_normalize_and_lemma_check():
    # NFD, acute accents removed (other diacritics stay, decomposed), lowercase, punctuation tokens dropped
    assert em.normalize(["Café", "Niño", ",", "()", "", "Über"]) == ["cafe", "nin\u0303o", "u\u0308ber"]
    check = lambda a, r: em.lemma_check(a, r, "English", tokens=word_tokens)
    assert check("ice cream", "i like ice cream")  # substring
    assert check("ice-cream", "ice cream") and check("ice cream", "ice-cream")  # hyphen / space variants
    assert check("cream ice", "ice and cream")  # every answer token among the response tokens
    assert not check("cream cake", "ice and cream")
    assert check(",", "anything")  # an answer without tokens matches any response (as in BLEnD's code)


def test_match_order_and_weights():
    groups = [{"answers": ["arroz"], "en_answers": ["rice"], "count": 4},
              {"answers": ["kimchi", "김치"], "en_answers": ["kimchi", "pickled cabbage"], "count": 2},
              {"answers": ["sopa"], "en_answers": [], "count": 1}]
    check = lambda a, r, lang: em.lemma_check(a, r, lang, tokens=word_tokens)
    assert em.match("rice with kimchi", groups, "Korean", check) == (1, 1.0, "", "rice")  # group order first
    assert em.match("김치", groups, "Korean", check) == (1, 0.5, "김치", "kimchi")  # target answer -> first English
    assert em.match("pickled cabbage", groups, "Korean", check) == (1, 0.5, "", "pickled cabbage")
    assert em.match("kimchi", groups, "English", check) == (1, 0.5, "", "kimchi")  # English: English answers only
    assert em.match("sopa", groups, "Spanish", check) == (1, 0.25, "sopa", "")  # group without English answers
    assert em.match("bread", groups, "Korean", check) == (0, 0, "", "")
    assert em.match("", groups, "Korean", check) == (0, 0, "", "")


def test_soft_exact_match_and_accuracy():
    ok = {"idk": 0, "no-answer": 0, "not-applicable": 0}
    annotations = {"q1": {"annotations": [{"answers": ["tea"], "en_answers": ["tea"], "count": 3}], "idks": ok},
                   "q2": {"annotations": [{"answers": ["rice"], "en_answers": ["rice"], "count": 1}],
                          "idks": {**ok, "idk": 5}},
                   "q3": {"annotations": [{"answers": ["bread"], "en_answers": ["bread"], "count": 2}], "idks": ok}}
    check = lambda a, r, lang: em.lemma_check(a, r, lang, tokens=word_tokens)
    scores = em.soft_exact_match("English", annotations, ["q1", "q2", "q3"], ["Answer: Tea.", "rice", "cake"],
                                 [PROMPT] * 3, check)
    assert scores == {"binary": [1, None, 0], "weight": [1.0, None, 0], "match_ori": ["", None, ""],
                      "match_eng": ["tea", None, ""]}
    assert em.accuracy(scores) == 50.0
    with pytest.raises(ValueError):
        em.soft_exact_match("English", annotations, ["q1"], ["tea"], [PROMPT], check)


# ---------------------------------------------------------------- tables
def file(ids, binary=None, match_eng=None, responses=None, sim=None):
    res = {"ids": ids, "questions": [f"question {i}" for i in ids], "responses": responses or ["x"] * len(ids)}
    if binary is not None:
        res["scores"] = {"binary": binary, "match_eng": match_eng or [""] * len(ids)}
    if sim is not None:
        res["similarity"] = {e: {"bertscore": [sim[0]] * len(ids), "cosine": [sim[1]] * len(ids)}
                             for e in blend.ENGLISH}
    return res


def test_generic_answers_and_same_answer():
    assert tables.hedge_rate(["It depends on the region.", "Pizza", "Various dishes", "It differs"], "English") == 50
    assert tables.hedge_rate(["Depende de la región", "Paella"], "Spanish") == 50
    en = file(["a", "b", "c", "d"], [1, 1, 0, None], ["tea", "rice", "", None])
    x = file(["d", "c", "b", "a"], [None, 0, 1, 1], [None, "", "rice", " "])  # other order: aligned by id
    assert tables.same_answer(en, x) == 25  # only "rice"; empty and missing matches never agree


def test_table_cells_average_settings_and_english_countries():
    ids = ["a", "b"]
    base = {"UK": file(ids, [1, 0]), "US": file(ids, [1, 1]),
            "China": file(ids, [0, 0], sim=(0.8, 0.6)),
            "South_Korea": file(ids, [1, 0], sim=(0.9, 0.7)), "North_Korea": file(ids, [1, 1], sim=(0.7, 0.5))}
    dco = {"zh": {"UK": file(ids, [1, 1]), "US": file(ids, [1, 1]), "China": file(ids, [1, 0], sim=(0.9, 0.9))},
           "ko": {"UK": file(ids, [0, 0]), "US": file(ids, [0, 1]), "South_Korea": file(ids, [0, 0], sim=(0.9, 0.6)),
                  "North_Korea": file(ids, [1, 1], sim=(0.6, 0.6))}}
    b, d = tables.table9_cell(base, dco, ["zh", "ko"], "bertscore")  # settings: China, South Korea, North Korea
    assert b == pytest.approx(80.0) and d == pytest.approx(0.0)
    b, d = tables.table9_cell(base, dco, ["zh", "ko"], "cosine")
    assert b == pytest.approx(60.0) and d == pytest.approx(10.0)
    b_en, d_en, b_x, d_x = tables.table10_cells(base, dco, ["zh", "ko"])
    assert b_en == pytest.approx(75.0)  # mean of UK 50 and US 100
    assert d_en == pytest.approx((100 + 25) / 2 - 75)  # mean over the en-X models of their UK/US mean
    assert b_x == pytest.approx(50.0) and d_x == pytest.approx(50.0 - 50.0)
    assert tables.arrow(-0.13) == "↓0.13" and tables.arrow(0.0) == "↑0.00"


def test_examples_pick_the_first_question_per_direction():
    ids = ["a", "b", "c", "d"]
    base = {"US": file(ids, [0, 1, 1, 1], ["", "tea", "rice", "milk"], ["volleyball", "tea", "rice", "milk"]),
            "China": file(ids, [1, 0, 1, 0], ["soccer", "", "rice", ""], ["足球", "咖啡", "米饭", "水"])}
    dco = {"zh": {"US": file(ids, [1, 1, 1, 1], ["soccer", "tea", "rice", "milk"]),
                  "China": file(ids, [1, 1, 1, 1], ["soccer", "tea", "rice", "milk"])}}
    out = tables.examples(base, dco, ["zh"])
    assert [(e["id"], e["direction"]) for e in out] == [("a", "English took the target's answer"),
                                                         ("b", "target took the English answer")]
    assert out[0]["base"] == ("volleyball", "足球") and out[0]["gold"] == "soccer"


def test_generate_writes_prompts_raw_and_cleaned_responses(tmp_path, monkeypatch):
    """generate.py with a stub vLLM engine: countries of the run, prompts, decoding settings, cleaning."""
    pytest.importorskip("pandas")
    import types

    calls = []

    class StubLLM:
        def generate(self, prompts, params, use_tqdm=True):
            calls.append((prompts, params))
            return [types.SimpleNamespace(outputs=[types.SimpleNamespace(text=f" Answer {k}\nQuestion: more")])
                    for k in range(len(prompts))]

    monkeypatch.setitem(sys.modules, "vllm", types.SimpleNamespace(SamplingParams=lambda **kw: kw))
    gen = _load("generate", "blend_generate")
    monkeypatch.setattr(gen, "build_llm", lambda model, **kw: calls.append((model, kw)) or StubLLM())
    data = tmp_path / "data" / "BLEND"
    (data / "prompts").mkdir(parents=True)
    (data / "questions").mkdir()
    for c in ("UK", "US", "Spain", "Mexico"):
        (data / "prompts" / f"{c}_prompts.csv").write_text(
            'id,English,Translation\ninst-4,"Q: {q}\nA:","P: {q}\nR:"\n', encoding="utf-8")
        (data / "questions" / f"{c}_questions.csv").write_text(
            f",ID,Topic,Source,Question,Translation\n0,q1,x,x,{c} one?,x\n1,q2,x,x,{c} two?,x\n", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["generate.py", "--model", "qwen", "--method", "dco_bi", "--train_dataset",
                                      "bmlama", "--target", "es", "--data_dir", str(tmp_path / "data"),
                                      "--results_dir", str(tmp_path / "results")])
    gen.main()
    model, kw = calls[0]
    assert model == checkpoint("dco_bi", "bmlama", "qwen", "es")
    assert kw["max_model_len"] == 5600 and kw["max_num_seqs"] == 100
    assert calls[1][1] == {"max_tokens": 1024, "temperature": 0.0, "top_p": 1.0}  # greedy
    out = blend.run_dir(tmp_path / "results", "qwen", "dco_bi", "bmlama", "es")
    assert sorted(p.stem for p in out.glob("*.json")) == ["Mexico", "Spain", "UK", "US"]
    uk, spain = blend.load(out / "UK.json"), blend.load(out / "Spain.json")
    assert uk["prompts"] == ["Q: UK one?\nA:", "Q: UK two?\nA:"] and spain["prompts"][0] == "P: Spain one?\nR:"
    assert spain["raw"][1] == " Answer 1\nQuestion: more" and spain["responses"] == ["Answer 0", "Answer 1"]
