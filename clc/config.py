"""Models, datasets, languages, data sources, evaluation settings, result-folder conventions, checkpoint names and
defaults shared by all experiments of the paper."""
from dataclasses import dataclass
from pathlib import Path

SEED = 0  # seed of the train/test split and of the DCO training-pair sampling
BOOTSTRAP_RESAMPLES = 10_000  # paired bootstrap over test questions (App. A, Significance testing)
DEV_SIZE = 200  # dev split: the last DEV_SIZE training questions (INCLINE sigma and RTV configuration)
FIT_SIZE = 300  # fit split: the first FIT_SIZE training questions (RTV vectors)

MODELS = {  # short name used in result paths -> Hugging Face model id
    "qwen": "Qwen/Qwen2.5-7B-Instruct",
    "gemma": "google/gemma-3-4b-it",
    "aya": "CohereLabs/aya-expanse-8b",
}
MODEL_LABELS = {"qwen": "Qwen2.5", "gemma": "Gemma3", "aya": "Aya"}


def model_key(model: str) -> str:
    """Result-path name of a model: its MODELS key, or the Hugging Face id with '/' replaced by '-'."""
    return model if model in MODELS else model.replace("/", "-")


@dataclass(frozen=True)
class Dataset:
    """A closed-form benchmark. Both formats hold the same items in the same row order:

    - cloze format (`cloze_revision`, downloaded to data/<folder>/<lang>.tsv): prompts with a <mask> slot; this is what
      the scorer ranks candidates on (every result in the paper);
    - prompt + answer format (`sampling_revision`, read through `datasets`): the format of the split files and of the
      DCO training pairs. For BMLAMA it joins the text after the answer slot without the space (prompt "Koke plays
      in", candidate " forwardposition." for the cloze "Koke plays in <mask> position."); MMMLU and XCSQA give the
      same texts in both formats.
    """

    label: str
    hf_name: str
    folder: str
    langs: tuple[str, ...]  # English first; this order is used to build the joint training pairs
    parse: str  # TSV columns: "text" (", "-separated), "letter" (one gold letter), "lists" (list literals)
    cloze_revision: str
    sampling_revision: str | None = None
    n_train: int = 0  # training questions of the seed-0 split (0: no split, every item is a test item)
    n_pairs: int = 0  # DCO training pairs per en-X pair (bilingual)
    n_pairs_joint: int = 0  # DCO training pairs drawn over all language pairs (joint)


DATASETS = {
    "bmlama": Dataset(
        "BMLAMA", "JRQi/BMLAMA17", "BMLAMA17",
        tuple("en fr nl es ru ja zh ko vi el hu he tr ca ar uk fa".split()), "text",
        cloze_revision="1b4ef3c7fcaf0518c11be9a6b1b0618a7e5a4e92",
        sampling_revision="fac557132b303c236e41894be7f8a501a38e7742",
        n_train=5000, n_pairs=5000, n_pairs_joint=30000),
    "mmmlu": Dataset(
        "MMMLU", "JRQi/MMMLU", "MMMLU",
        tuple("en ar bn de es fr hi id it ja ko pt sw yo zh".split()), "letter",
        cloze_revision="ecc07da1700871a3af4767852ddf1181ca292477",
        sampling_revision="441d67352a48e26075db3a57e11632a4354b0ee9",
        n_train=5000, n_pairs=5000, n_pairs_joint=30000),
    "xcsqa": Dataset(
        "XCSQA", "JRQi/XCSQA", "XCSQA",
        tuple("en zh de es fr it ja nl pl pt ru ar vi hi sw ur".split()), "letter",
        cloze_revision="54a62768ad4d3ba638d052f10dae3b7f4d3698e7",
        sampling_revision="9b755f42ed2634cca09bf3d52c7689ea1773a3c5",
        n_train=800, n_pairs=5600, n_pairs_joint=24000),
    # GEOMLAMA has no split. Both folders are converted from JRQi/geomlama by experiments/0_data/make_geomlama.py:
    # each language's own country with the country mention removed (the main setting), and the country-explicit
    # prompts of all five countries (language x country grid).
    "geomlama": Dataset(
        "GEOMLAMA", "JRQi/geomlama", "GEOMLAMA", ("en", "zh", "hi", "fa", "sw"), "lists",
        cloze_revision="451c0c880c5ef00b54dbb25bb685ad0af0eab8f6"),
    "geomlama-grid": Dataset(
        "GEOMLAMA (country named)", "JRQi/geomlama", "GEOMLAMA_grid", ("en", "zh", "hi", "fa", "sw"), "lists",
        cloze_revision="451c0c880c5ef00b54dbb25bb685ad0af0eab8f6"),
}
TRAINING_DATASETS = ("bmlama", "mmmlu", "xcsqa")  # post-training data and the data INCLINE and RTV are fitted on
GEOMLAMA_COUNTRIES = {"en": "us", "zh": "china", "hi": "india", "fa": "iran", "sw": "kenya"}

GLOBAL_MMLU = ("CohereLabs/Global-MMLU", "0e619dbeb34206cd48705a1a0ea7fb21cae09993")  # cultural-sensitivity labels

# ---------------------------------------------------------------- evaluation settings
# Transfer settings (Sec. 4.2: MMMLU; Sec. 5.1: GEOMLAMA): evaluation dataset -> training dataset -> the target
# languages both datasets share, in the paper's order (RTV fits its transfer vectors on these languages in this order).
# The option-text MMMLU runs and the GEOMLAMA grid use the same languages as MMMLU and GEOMLAMA.
TRANSFER_TARGETS = {
    "mmmlu": {"bmlama": ("fr", "es", "ar", "ja", "zh", "ko"),
              "xcsqa": ("zh", "de", "es", "fr", "it", "ja", "pt", "ar", "hi", "sw")},
    "geomlama": {"bmlama": ("zh", "fa"), "mmmlu": ("zh", "hi", "sw"), "xcsqa": ("zh", "hi", "sw")},
}


def setting_name(train_dataset: str, dataset: str) -> str:
    """Result folder of a setting: the evaluation dataset in-domain, <train>_<eval> after training on another one."""
    return dataset if dataset == train_dataset else f"{train_dataset}_{dataset}"


def eval_dataset(setting: str) -> str:
    """bmlama -> bmlama; bmlama_mmmlu (trained on BMLAMA, evaluated on MMMLU) -> mmmlu."""
    return setting.rsplit("_", 1)[-1]


def evaluations(train_dataset: str) -> list[str]:
    """Datasets on which the paper evaluates methods trained or fitted on `train_dataset`: in-domain first, then
    MMMLU (from BMLAMA and XCSQA) and GEOMLAMA."""
    return [train_dataset] + [ev for ev, sources in TRANSFER_TARGETS.items() if train_dataset in sources]


def target_langs(train_dataset: str, dataset: str) -> list[str]:
    """Target languages of a setting: all of the dataset's in-domain, the shared ones for a transfer."""
    if dataset == train_dataset:
        return list(DATASETS[dataset].langs[1:])
    return list(TRANSFER_TARGETS[dataset][train_dataset])


# ---------------------------------------------------------------- reference runs
# Result folders of the un-intervened models (results/<setting>/<model>/<folder>/):
#   base     the base model under the vLLM scorer of clc.scoring (the "Base" rows of the paper);
#   base_hf  the base model under the Hugging Face scorer shared by INCLINE (hidden) and RTV (clc.hfscoring).
# REFERENCE: the un-intervened model scored like a method (default: base). INCLINE never intervenes on English: its
# runs store the target languages only, and their English results are read from this folder.
REFERENCE = {"incline_hidden_bi": "base_hf", "rtv_joint": "base_hf"}
# INCLINE (FFN) has its own scorer (fp32, unbatched). Its un-intervened counterpart is the same pipeline at sigma 0,
# run for the same setting and en-X pairs (methods/incline: <method>_sigma0).
SIGMA0 = {"incline_ffn_bi": "incline_ffn_bi_sigma0"}


def reference(method: str) -> str:
    """Result folder of the un-intervened model scored like `method` (English of INCLINE runs)."""
    return REFERENCE.get(method, "base")


def compared_with(method: str, setting: str, legacy: bool = False) -> tuple[str, str]:
    """(setting, method folder) of the run that the results of `method` in `setting` are compared with: the
    un-intervened model under the same scorer. For INCLINE (FFN) that is its own run at sigma 0 (English: the base
    model's in both). With legacy, as in the submitted paper: INCLINE (FFN) is compared with the vLLM base model
    in-domain and on MMMLU, and with its sigma-0 run on GEOMLAMA only."""
    ev = eval_dataset(setting)
    if method in SIGMA0 and (not legacy or ev == "geomlama"):
        return setting, SIGMA0[method]
    return ev, reference(method)


# ---------------------------------------------------------------- post-trained checkpoints
HUB_USER = "Betswish"


def checkpoint_name(method: str, dataset: str, model: str, target: str | None = None) -> str:
    """Name of the paper's post-trained checkpoint: its Hugging Face repository without the user, and the folder name
    of a locally trained one (bilingual methods need the target language)."""
    m = MODELS[model].replace("/", "-")
    d = DATASETS[dataset]
    names = {
        "dco_bi": f"seed0_sample{d.n_pairs}_{dataset}_{m}_en-{target}_DCO_1.0",
        "mapo_bi": f"seed0_sample{d.n_pairs}_{dataset}_{m}_en-{target}_MAPO_5e-06",
        "lidr_bi": f"seed0_sample{d.n_pairs}_{dataset}_{m}_en-{target}_LIDR_5e-06",
        "dco_joint": f"seed0_sample{d.n_pairs_joint}_{dataset}_{m}_multi_allpairs_DCO_1.0",
        "mapo_joint": f"seed0_{dataset}_{m}_multi_0.1_MAPO_5e-06",
        "lidr_joint": f"seed0_{dataset}_{m}_multi_0.1_LIDR_5e-06",
        "calm_joint": f"seed0_{dataset}_{m}_multi_0.1_CALM_1e-06",
    }
    if method.endswith("_bi") and target is None:
        raise ValueError(f"{method} is bilingual: give the target language")
    return names[method]


def is_trained(folder: str | Path) -> bool:
    """Does a checkpoint folder hold trained weights?"""
    return any(Path(folder).glob("*.safetensors"))


def checkpoint(method: str, dataset: str, model: str, target: str | None = None,
               checkpoints_dir: str | Path | None = None) -> str:
    """The paper's post-trained checkpoint: <checkpoints_dir>/<name> if that folder holds trained weights (e.g. from
    experiments/1_in_domain/train.sh), otherwise its Hugging Face id <HUB_USER>/<name>."""
    name = checkpoint_name(method, dataset, model, target)
    if checkpoints_dir is not None and is_trained(Path(checkpoints_dir) / name):
        return str(Path(checkpoints_dir) / name)
    return f"{HUB_USER}/{name}"


def model_to_load(model: str, method: str = "base", train_dataset: str | None = None, target: str | None = None,
                  path: str | None = None, checkpoints_dir: str | Path | None = None) -> str:
    """The model an evaluation run loads: `path` if given, the base model (MODELS) for method "base", otherwise the
    paper's checkpoint of `method` (checkpoint(); KeyError or ValueError if there is none)."""
    if path:
        return path
    if method == "base":
        return MODELS.get(model, model)
    return checkpoint(method, train_dataset, model, target, checkpoints_dir)
