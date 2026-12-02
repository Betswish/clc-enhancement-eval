"""Candidate scoring with vLLM, and the result files shared by all experiments.

Scoring (identical to the scorers behind the paper's results): each candidate is filled into the prompt's <mask> slot
and the whole text is scored by its average negative log-likelihood (NLL) over all tokens but the first (vLLM prompt
log-probabilities, bf16, seed 2024). Candidates are ranked by increasing NLL; ties keep the candidate order.

Result layout, one JSON file per evaluated language:

    results/<setting>/<model>/<method>/<lang>.json          one model for all languages (base, joint methods, RTV)
    results/<setting>/<model>/<method>/en-<x>/<lang>.json   one model per en-X pair (bilingual methods, INCLINE)

<setting> is the evaluation dataset for base models and in-domain runs, and <train>_<eval> for cross-domain runs
(e.g. bmlama_mmmlu; clc.config.setting_name); <model> is a key of clc.config.MODELS (clc.config.model_key). A pair
folder without en.json means English was not intervened (INCLINE): its English side is the reference model's
(clc.config.reference). A file holds:
    ids       dataset row of each item;     gold     positions of the gold answers in the candidate list;
    ranked    candidate positions by increasing NLL;  nll   the NLLs in that order;   accuracy;   meta (free-form).
"""
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .config import eval_dataset, reference
from .data import MASK, Example


@dataclass
class LangResult:
    """Ranked candidates of one model on one language's items."""

    ids: list[int]
    gold: list[list[int]]
    ranked: list[list[int]]
    nll: list[list[float]]
    accuracy: float
    meta: dict = field(default_factory=dict)

    def aligned(self, ids: list[int]) -> "LangResult":
        """The same result with its items in the order of `ids` (which must be the same items)."""
        if ids == self.ids:
            return self
        pos = {i: k for k, i in enumerate(self.ids)}
        if len(pos) != len(self.ids) or set(pos) != set(ids) or len(ids) != len(self.ids):
            raise ValueError("results cover different items")
        take = [pos[i] for i in ids]
        return LangResult(list(ids), [self.gold[k] for k in take], [self.ranked[k] for k in take],
                          [self.nll[k] for k in take], self.accuracy, self.meta)


# ---------------------------------------------------------------- scoring (GPU)
def fill(prompt: str, candidate: str) -> str:
    """The text scored for a candidate: the prompt with the candidate in its <mask> slot."""
    return prompt.replace(MASK, candidate)


def average_nll(prompt_logprobs) -> float:
    """Mean NLL over the scored tokens of a vLLM prompt (the first token has no log-probability)."""
    values = [next(iter(entry.values())).logprob for entry in prompt_logprobs if entry is not None]
    return -sum(values) / len(values) if values else float("inf")


def build_llm(model: str, max_model_len: int = 8192, gpu_memory_utilization: float = 0.85,
              tensor_parallel_size: int | None = None, download_dir: str | None = None,
              max_num_batched_tokens: int | None = None, max_num_seqs: int | None = None,
              enable_prefix_caching: bool = False):
    """vLLM engine with the settings used for the paper (bf16, seed 2024; all visible GPUs by default)."""
    import torch
    from vllm import LLM

    kwargs = {
        "model": model,
        "tensor_parallel_size": tensor_parallel_size or max(1, torch.cuda.device_count()),
        "gpu_memory_utilization": gpu_memory_utilization,
        "dtype": torch.bfloat16,
        "distributed_executor_backend": "mp",
        "trust_remote_code": True,
        "max_model_len": max_model_len,
        "seed": 2024,
        "disable_custom_all_reduce": True,
        "download_dir": download_dir,
    }
    if max_num_batched_tokens is not None:
        kwargs["max_num_batched_tokens"] = max_num_batched_tokens
    if max_num_seqs is not None:
        kwargs["max_num_seqs"] = max_num_seqs
    if enable_prefix_caching:
        kwargs["enable_prefix_caching"] = True
    return LLM(**kwargs)


def score_examples(llm, examples: list[Example], batch_size: int = 50_000) -> list[dict[str, float]]:
    """{candidate: NLL} for every example. Filled prompts go to vLLM in example and candidate order, batch_size at a
    time. A candidate listed twice keeps one entry (first position, score of its last occurrence)."""
    from vllm import SamplingParams

    params = SamplingParams(max_tokens=1, temperature=0.0, prompt_logprobs=0, detokenize=False)
    scores: list[dict[str, float]] = [{} for _ in examples]
    batch: list[tuple[int, str, str]] = []

    def flush():
        outputs = llm.generate([text for _, _, text in batch], params, use_tqdm=True)
        for (k, candidate, _), out in zip(batch, outputs):
            scores[k][candidate] = average_nll(out.prompt_logprobs)
        batch.clear()

    for k, ex in enumerate(examples):
        for candidate in ex.candidates:
            batch.append((k, candidate, fill(ex.prompt, candidate)))
            if len(batch) >= batch_size:
                flush()
    if batch:
        flush()
    return scores


def rank(ids: list[int], examples: list[Example], scores: list[dict[str, float]],
         meta: dict | None = None) -> LangResult:
    """Rank each example's candidates by NLL. Accuracy: share of the gold answers among the top-|gold| candidates
    (top-1 accuracy for single-answer datasets), averaged over examples."""
    gold, ranked, nll, correct = [], [], [], 0.0
    for ex, sc in zip(examples, scores):
        candidates = list(sc)
        order = sorted(sc.items(), key=lambda item: item[1])
        top = [c for c, _ in order][:len(ex.gold_answers)]
        gold.append([candidates.index(a) for a in ex.gold_answers])
        ranked.append([candidates.index(c) for c, _ in order])
        nll.append([s for _, s in order])
        correct += sum(a in top for a in ex.gold_answers) / len(ex.gold_answers)
    return LangResult(list(ids), gold, ranked, nll, correct / len(examples), dict(meta or {}))


# ---------------------------------------------------------------- result files
def result_dir(results_dir: str | Path, setting: str, model: str, method: str, target: str | None = None) -> Path:
    d = Path(results_dir) / setting / model / method
    return d / f"en-{target}" if target else d


def save_result(path: str | Path, result: LangResult) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(asdict(result), f)


def load_result(path: str | Path) -> LangResult:
    with open(path) as f:
        return LangResult(**json.load(f))


def is_bilingual(results_dir: str | Path, setting: str, model: str, method: str) -> bool:
    return any(result_dir(results_dir, setting, model, method).glob("en-*"))


def load_run(results_dir: str | Path, setting: str, model: str, method: str, targets: list[str],
             ids: list[int] | None = None) -> dict[str, tuple[LangResult, LangResult]]:
    """{x: (English result, x result)} of one run for every target language x, items aligned to `ids` if given.

    A joint run (one model for all languages) shares one English result; a bilingual run has one per en-X pair, or
    the reference model's English result if the pair folder has no en.json (English not intervened).
    """
    cache: dict[Path, LangResult] = {}

    def get(path: Path) -> LangResult:
        if path not in cache:
            res = load_result(path)
            cache[path] = res.aligned(ids) if ids is not None else res
        return cache[path]

    ref = result_dir(results_dir, eval_dataset(setting), model, reference(method))
    bilingual = is_bilingual(results_dir, setting, model, method)
    run = {}
    for x in targets:
        d = result_dir(results_dir, setting, model, method, x if bilingual else None)
        en = d / "en.json"
        if bilingual and not en.exists():
            en = ref / "en.json"
        run[x] = (get(en), get(d / f"{x}.json"))
    return run
