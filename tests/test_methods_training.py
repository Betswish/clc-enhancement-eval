"""Pure functions of the post-training methods (clc.preference, clc.training, methods/mapo, lidr, calm, dco):
preference pairs, the CALM majority vote and Table 4, the DCO reference log-probabilities and loss, checkpoint names,
and the paper's hyperparameters (Table 15)."""
import importlib.util
import math
import sys
from pathlib import Path

import pytest

from clc import preference, training
from clc.config import DATASETS, checkpoint, checkpoint_name, is_trained
from clc.data import Example, split_ids

ROOT = Path(__file__).resolve().parents[1]


def load(path: str, name: str):
    """Import a method's script under a unique module name, with its folder first on sys.path as when it runs as a
    script (every method folder has a train.py)."""
    folder = str((ROOT / path).parent)
    sys.path.insert(0, folder)
    sys.modules.pop("train", None)
    try:
        spec = importlib.util.spec_from_file_location(name, ROOT / path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(folder)
    return module


mapo = load("methods/mapo/train.py", "mapo_train")
lidr = load("methods/lidr/train.py", "lidr_train")
calm = load("methods/calm/train.py", "calm_train")
table4 = load("methods/calm/table4.py", "calm_table4")
dco = load("methods/dco/train.py", "dco_train")
ref_logprobs = load("methods/dco/ref_logprobs.py", "dco_ref_logprobs")


def test_dpo_row_moves_the_space_into_the_candidates():
    ex = Example("Charles II of Spain was born in <mask>.", ["Madrid"], ["London", "Madrid"])
    assert preference.dpo_row(ex, 1, 0) == {"prompt": "Charles II of Spain was born in", "chosen": " Madrid.",
                                            "rejected": " London."}
    zh = Example("西班牙的查理二世出生于<mask>。", ["马德里"], ["伦敦", "马德里"])  # no space: unchanged
    assert preference.dpo_row(zh, 1, 0) == {"prompt": "西班牙的查理二世出生于", "chosen": "马德里。", "rejected": "伦敦。"}
    mc = Example("Question: q\nA. a\nB. b\nAnswer:<mask>", [" B"], [" A", " B"])  # option letters
    assert preference.dpo_row(mc, 1, 0) == {"prompt": "Question: q\nA. a\nB. b\nAnswer:", "chosen": " B",
                                            "rejected": " A"}


def examples(lang: str, n: int) -> list[Example]:
    return [Example(f"{lang} q{i} <mask>.", [f"{lang}{i}c0"], [f"{lang}{i}c{j}" for j in range(3)]) for i in range(n)]


def test_mapo_pairs_follow_the_english_answer():
    en_top, x_top = [0, 1, 2, 2], [0, 2, 1, 2]
    pairs = preference.mapo_pairs(en_top, x_top, examples("fr", 4))
    assert pairs == [{"prompt": "fr q1", "chosen": " fr1c1.", "rejected": " fr1c2."},
                     {"prompt": "fr q2", "chosen": " fr2c2.", "rejected": " fr2c1."}]


def test_lidr_pairs_add_the_mirrored_english_pair():
    en_top, x_top = [0, 1, 2], [0, 2, 2]
    en, fr = examples("en", 3), examples("fr", 3)
    pairs = lidr.lidr_pairs(en_top, x_top, en, fr)
    assert pairs[0::2] == preference.mapo_pairs(en_top, x_top, fr)  # target-language pairs are MAPO's
    assert pairs[1::2] == [{"prompt": "en q1", "chosen": " en1c1.", "rejected": " en1c2."}]


def test_calm_majority_breaks_ties_by_order():
    assert calm.majority([2, 1, 1, 0]) == 1
    assert calm.majority([2, 1, 1, 2]) == 2  # tie: the answer that occurs first
    assert calm.majority([1, 2, 2, 1]) == 1


def test_calm_pairs():
    order = ["fr", "en", "de"]
    top = {"fr": [0, 1, 2], "en": [0, 1, 0], "de": [0, 2, 1]}  # all agree; majority 1; three-way tie -> fr's 2
    ex = {lang: examples(lang, 3) for lang in order}
    pairs = calm.calm_pairs(top, ex, order)
    assert pairs["fr"] == []
    assert pairs["en"] == [{"prompt": "en q2", "chosen": " en2c2.", "rejected": " en2c0."}]
    assert pairs["de"] == [{"prompt": "de q1", "chosen": " de1c1.", "rejected": " de1c2."},
                           {"prompt": "de q2", "chosen": " de2c2.", "rejected": " de2c1."}]


def test_table4_chosen_correct():
    order = ["fr", "en", "de"]
    top = {"fr": [0, 1, 2, 1], "en": [0, 1, 0, 1], "de": [0, 2, 1, 1]}  # majorities 0, 1, 2 (tie: fr's), 1
    gold = [0, 1, 0, 0]
    # pairs: en q2 (chosen 2, wrong); de q1 (chosen 1, right), de q2 (chosen 2, wrong); fr none
    ratios = table4.chosen_correct(top, gold, order)
    assert ratios["en"] == 0.0 and ratios["de"] == 0.5 and math.isnan(ratios["fr"])


def test_calm_tie_order_covers_the_languages():
    for name, order in calm.TIE_ORDER.items():
        assert sorted(order) == sorted(DATASETS[name].langs)


@pytest.mark.parametrize("n_items, n_train", [(6792, 5000), (13942, 5000), (1000, 800)])
def test_train_ids_are_ascending_and_match_the_original_order(n_items, n_train):
    """The paper's pair builders iterated a set of training ids, which is ascending for these sizes in CPython."""
    train = split_ids(n_items, n_train)["train"]
    ids = preference.train_ids(n_items, {6792: "bmlama", 13942: "mmmlu", 1000: "xcsqa"}[n_items])
    assert ids == sorted(train) == list(set(train))


def test_reference_logps():
    row = {"prompt_1": "p1", "chosen_1": " c1", "rejected_1": " r1", "prompt_2": "p2", "chosen_2": " c2",
           "rejected_2": " r2"}
    assert ref_logprobs.texts(row) == ["p1", "p1 c1", "p1 r1", "p2", "p2 c2", "p2 r2"]
    ref = ref_logprobs.reference_logps([-5.0, -7.5, -9.0, -6.0, -6.25, -8.0])
    assert ref == {"ref_chosen_1_logp": -2.5, "ref_chosen_2_logp": -0.25, "ref_rejected_1_logp": -4.0,
                   "ref_rejected_2_logp": -2.0}

    class Logprob:
        def __init__(self, logprob):
            self.logprob = logprob

    assert ref_logprobs.summed_logprob([None, {7: Logprob(-1.5)}, {3: Logprob(-0.25)}]) == -1.75


def test_hyperparameters_of_table_15():
    """Learning rates and betas of Table 15, consistent with the checkpoint names of clc.config."""
    assert (mapo.LEARNING_RATE, mapo.BETA) == (5e-6, 0.1)
    assert (lidr.LEARNING_RATE, lidr.BETA, lidr.RPO_ALPHA) == (5e-6, 0.1, 1.0)
    assert (calm.LEARNING_RATE, calm.BETA) == (1e-6, 0.1)
    assert (dco.LEARNING_RATE, dco.BETA) == (1e-5, 1.0)
    assert training.BATCH_SIZE == 4
    assert training.TRAINING_ARGS["num_train_epochs"] == 1 and training.TRAINING_ARGS["bf16"]
    assert checkpoint("mapo_bi", "bmlama", "qwen", "fr").endswith(f"_MAPO_{mapo.LEARNING_RATE}")
    assert checkpoint("lidr_joint", "bmlama", "qwen").endswith(f"_multi_{lidr.BETA}_LIDR_{lidr.LEARNING_RATE}")
    assert checkpoint("calm_joint", "bmlama", "qwen").endswith(f"_multi_{calm.BETA}_CALM_{calm.LEARNING_RATE}")
    assert checkpoint("dco_bi", "xcsqa", "qwen", "fr").endswith(f"_en-fr_DCO_{dco.BETA}")


def test_checkpoint_names_and_local_checkpoints(tmp_path):
    name = "seed0_bmlama_Qwen-Qwen2.5-7B-Instruct_multi_0.1_CALM_1e-06"  # the Hub's (upper-case) CALM name
    assert checkpoint_name("calm_joint", "bmlama", "qwen") == name
    assert checkpoint("calm_joint", "bmlama", "qwen") == f"Betswish/{name}"
    assert checkpoint("dco_joint", "xcsqa", "aya") == \
        "Betswish/seed0_sample24000_xcsqa_CohereLabs-aya-expanse-8b_multi_allpairs_DCO_1.0"
    with pytest.raises(ValueError):
        checkpoint_name("dco_bi", "bmlama", "qwen")  # bilingual: target language needed
    (tmp_path / name).mkdir()
    assert checkpoint("calm_joint", "bmlama", "qwen", checkpoints_dir=tmp_path) == f"Betswish/{name}"  # no weights
    (tmp_path / name / "model.safetensors").write_text("")
    assert checkpoint("calm_joint", "bmlama", "qwen", checkpoints_dir=tmp_path) == str(tmp_path / name)
    assert is_trained(tmp_path / name)


def test_lidr_checkpoint_names():
    names = lidr.run_names("bilingual", "xcsqa", "gemma", "zh")
    assert names == {"iter1": "seed0_sample5600_xcsqa_google-gemma-3-4b-it_en-zh_LIDR-iter1_5e-06",
                     "final": "seed0_sample5600_xcsqa_google-gemma-3-4b-it_en-zh_LIDR_5e-06",
                     "predictions": "lidr_bi_iter1"}
    assert lidr.run_names("joint", "mmmlu", "qwen", None)["iter1"] == \
        "seed0_mmmlu_Qwen-Qwen2.5-7B-Instruct_multi_0.1_LIDR-iter1_5e-06"


def test_dco_loss_matches_the_fork():
    """dco_loss against the expression of the fork's SPOTrainer.spo_loss (constrained_logp=True, equal language
    weights), and its beta = 1 form |d1 + d2 - 2 (o1 + o2)| + |d1 - d2|."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("trl")
    dco_trainer = load("methods/dco/dco_trainer.py", "dco_trainer_module")
    g = torch.Generator().manual_seed(0)
    c1, r1, c2, r2, rc1, rr1, rc2, rr2 = (-10 * torch.rand(8, generator=g) for _ in range(8))
    for beta in (1.0, 0.5):
        loss = dco_trainer.dco_loss(c1, r1, c2, r2, rc1, rr1, rc2, rr2, beta=beta, device="cpu")
        s1 = 1.0  # lang1/lang2_learning_strength of the fork
        p1, q1 = c1 * s1 + (1.0 - s1) * c1.detach(), r1 * s1 + (1.0 - s1) * r1.detach()
        p2, q2 = c2 * s1 + (1.0 - s1) * c2.detach(), r2 * s1 + (1.0 - s1) * r2.detach()
        offset_1, offset_2 = rc1 - rr1, rc2 - rr2
        reward_1 = beta * (p1 - rc1 - q1 + rr1)
        reward_2 = (1.0 / beta) * (p2 - rc2 - q2 + rr2)
        fork = torch.abs(reward_1 + reward_2 - (offset_1 + offset_2)) + torch.abs(
            reward_1 - reward_2 - (offset_2 - offset_1))
        assert torch.equal(loss, fork)
    d1, d2, o1, o2 = c1 - r1, c2 - r2, rc1 - rr1, rc2 - rr2
    loss = dco_trainer.dco_loss(c1, r1, c2, r2, rc1, rr1, rc2, rr2, beta=1.0, device="cpu")
    assert torch.allclose(loss, (d1 + d2 - 2 * (o1 + o2)).abs() + (d1 - d2).abs(), atol=1e-5)


def test_dco_tokenize_and_collate():
    torch = pytest.importorskip("torch")
    pytest.importorskip("trl")
    dco_trainer = load("methods/dco/dco_trainer.py", "dco_trainer_module")

    class Tokenizer:  # one token per character
        bos_token_id = 1

        def __call__(self, text, add_special_tokens):
            assert not add_special_tokens
            return {"input_ids": [ord(c) for c in text]}

    row = {"prompt_1": "abcd", "chosen_1": "x", "rejected_1": "yz", "prompt_2": "ab", "chosen_2": "uvw",
           "rejected_2": "t", "ref_chosen_1_logp": -1.0, "ref_chosen_2_logp": -2.0, "ref_rejected_1_logp": -3.0,
           "ref_rejected_2_logp": -4.0}
    out = dco_trainer.tokenize_row(row, Tokenizer(), max_prompt_length=4)
    assert out["prompt_1_input_ids"] == [97, 98, 99, 100]  # BOS + 4 tokens, keep the last 4
    assert out["prompt_2_input_ids"] == [1, 97, 98] and out["chosen_2_input_ids"] == [117, 118, 119]
    assert out["ref_rejected_2_logps"] == -4.0
    batch = dco_trainer.DataCollatorForDCO(pad_token_id=0)([out])
    assert batch["prompt_2_input_ids"].tolist() == [[0, 1, 97, 98]]  # both languages' prompts padded on the left
    assert batch["prompt_2_attention_mask"].tolist() == [[0, 1, 1, 1]]
    assert batch["ref_chosen_1_logps"].dtype == torch.float32
    assert math.isclose(batch["ref_chosen_2_logps"].item(), -2.0)
