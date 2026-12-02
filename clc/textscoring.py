"""MMMLU with option-text answers (Sec. 4.2, "Isolating answer format": Table 5; App. B: Table 18).

The letter format (clc.scoring) scores the option letter after the full multiple-choice prompt
("Question: ...\\nA. ...\\nD. ...\\nAnswer: B"). The text format drops the listed options and scores each option's text
as the answer, on the answer tokens only:

    context       "Question: <question>\\nAnswer:"      (tokenized with the tokenizer's special tokens, e.g. BOS)
    continuation  " <option text>"                    (tokenized without special tokens)

score = mean negative log-likelihood of the continuation tokens given the context (vLLM prompt log-probabilities,
bf16, same engine settings as clc.scoring). Candidate i is option i, so gold positions, rankings and RankC are directly
comparable with the letter format. Options are ranked by index (a repeated option text keeps both positions); ties
keep the option order.
"""
from .data import Example
from .scoring import LangResult

LETTERS = "ABCD"
ANSWER = "\nAnswer:"


def split_options(prompt: str, letters: str = LETTERS) -> tuple[str, list[str]]:
    """'Question: q\\nA. a\\nB. b ...\\nAnswer:<mask>' -> ('Question: q', [a, b, ...]), searching the option markers
    from the end. Every MMMLU test prompt (all 15 languages) has this layout; other prompts raise ValueError."""
    end = prompt.rfind(ANSWER)
    if end < 0:
        raise ValueError(f"no {ANSWER!r} in prompt: {prompt[:80]!r}")
    options, stop = [], end
    for letter in reversed(letters):
        start = prompt.rfind(f"\n{letter}. ", 0, stop)
        if start < 0:
            raise ValueError(f"no option {letter} in prompt: {prompt[:80]!r}")
        options.insert(0, prompt[start + len(f"\n{letter}. "):stop].strip())
        stop = start
    return prompt[:stop], options


def text_items(examples: list[Example]) -> list[tuple[str, list[str], list[int]]]:
    """(context, option texts, gold positions) of each letter-format MMMLU example."""
    items = []
    for ex in examples:
        question, options = split_options(ex.prompt)
        items.append((question + ANSWER, options, [ex.candidates.index(g) for g in ex.gold_answers]))
    return items


def continuation_requests(tokenizer, pairs: list[tuple[str, str]]) -> tuple[list[dict], list[int]]:
    """vLLM token prompts (context + continuation ids) and the number of continuation tokens of each pair."""
    requests, lengths = [], []
    for context, continuation in pairs:
        context_ids = tokenizer(context).input_ids
        continuation_ids = tokenizer(continuation, add_special_tokens=False).input_ids
        requests.append({"prompt_token_ids": context_ids + continuation_ids})
        lengths.append(len(continuation_ids))
    return requests, lengths


def continuation_nll(prompt_logprobs, n: int) -> float:
    """Mean NLL of the last n prompt tokens (the continuation)."""
    values = [next(iter(entry.values())).logprob for entry in prompt_logprobs[-n:]]
    return -sum(values) / len(values)


def score_continuations(llm, pairs: list[tuple[str, str]], batch_size: int = 50_000) -> list[float]:
    """Continuation NLL of every (context, continuation) pair, batch_size requests per vLLM generate() call."""
    from vllm import SamplingParams

    params = SamplingParams(max_tokens=1, temperature=0.0, prompt_logprobs=0, detokenize=False)
    requests, lengths = continuation_requests(llm.get_tokenizer(), pairs)
    scores = []
    for i in range(0, len(requests), batch_size):
        outputs = llm.generate(requests[i:i + batch_size], params, use_tqdm=True)
        scores += [continuation_nll(out.prompt_logprobs, n) for out, n in zip(outputs, lengths[i:i + batch_size])]
    return scores


def score_items(llm, items: list[tuple[str, list[str], list[int]]], batch_size: int = 50_000) -> list[list[float]]:
    """NLL of every option of every item (items in order, options in order)."""
    pairs = [(context, " " + option) for context, options, _ in items for option in options]
    flat = iter(score_continuations(llm, pairs, batch_size))
    return [[next(flat) for _ in options] for _, options, _ in items]


def rank_options(ids: list[int], items: list[tuple[str, list[str], list[int]]], scores: list[list[float]],
                 meta: dict | None = None) -> LangResult:
    """Rank each item's options by increasing NLL. Accuracy: share of the gold options among the top-|gold|."""
    gold, ranked, nll, correct = [], [], [], 0.0
    for (_, _, g), s in zip(items, scores, strict=True):
        order = sorted(range(len(s)), key=lambda k: s[k])
        gold.append(list(g))
        ranked.append(order)
        nll.append([s[k] for k in order])
        correct += sum(k in order[:len(g)] for k in g) / len(g)
    return LangResult(list(ids), gold, ranked, nll, correct / len(items), dict(meta or {}))
