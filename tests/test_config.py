"""Settings, transfer target languages, the run each method is compared with, and the model a run loads
(clc.config)."""
import pytest

from clc.config import (DATASETS, SIGMA0, TRAINING_DATASETS, TRANSFER_TARGETS, compared_with, eval_dataset,
                        evaluations, model_to_load, reference, setting_name)


def test_settings_round_trip():
    for train in TRAINING_DATASETS:
        for ev in evaluations(train):
            assert eval_dataset(setting_name(train, ev)) == ev
    assert eval_dataset("bmlama_geomlama-grid") == "geomlama-grid" and eval_dataset("xcsqa_mmmlu-text") == "mmmlu-text"


def test_transfer_targets_are_shared_languages():
    for ev, sources in TRANSFER_TARGETS.items():
        for train, targets in sources.items():
            assert set(targets) <= set(DATASETS[train].langs[1:]) & set(DATASETS[ev].langs[1:]), (train, ev)


def test_compared_with():
    # post-trained models: the vLLM base model; INCLINE (hidden) and RTV: base_hf; English as the reference
    assert compared_with("dco_bi", "bmlama_mmmlu") == ("mmmlu", "base") == compared_with("dco_bi", "bmlama_mmmlu", True)
    assert compared_with("incline_hidden_bi", "xcsqa") == ("xcsqa", "base_hf")
    assert compared_with("rtv_joint", "mmmlu_geomlama", legacy=True) == ("geomlama", "base_hf")
    # INCLINE (FFN): its own sigma-0 run; the submitted paper: base except on GEOMLAMA
    for setting in ("bmlama", "bmlama_mmmlu", "xcsqa_geomlama"):
        assert compared_with("incline_ffn_bi", setting) == (setting, SIGMA0["incline_ffn_bi"])
    assert compared_with("incline_ffn_bi", "bmlama", legacy=True) == ("bmlama", "base")
    assert compared_with("incline_ffn_bi", "xcsqa_mmmlu", legacy=True) == ("mmmlu", "base")
    assert compared_with("incline_ffn_bi", "xcsqa_geomlama", legacy=True) == ("xcsqa_geomlama", "incline_ffn_bi_sigma0")
    assert reference("incline_ffn_bi") == reference("incline_ffn_bi_sigma0") == "base"  # English of both runs


def test_model_to_load(tmp_path):
    assert model_to_load("qwen") == "Qwen/Qwen2.5-7B-Instruct" and model_to_load("org/m") == "org/m"
    assert model_to_load("qwen", "dco_bi", "bmlama", "fr", path="ckpt/") == "ckpt/"
    name = "seed0_sample5000_bmlama_Qwen-Qwen2.5-7B-Instruct_en-fr_DCO_1.0"
    assert model_to_load("qwen", "dco_bi", "bmlama", "fr", checkpoints_dir=tmp_path) == f"Betswish/{name}"
    (tmp_path / name).mkdir()
    (tmp_path / name / "model-00001-of-00002.safetensors").write_text("")
    assert model_to_load("qwen", "dco_bi", "bmlama", "fr", checkpoints_dir=tmp_path) == str(tmp_path / name)
    with pytest.raises(KeyError):
        model_to_load("org/m", "dco_bi", "bmlama", "fr")  # no paper checkpoint for other models
