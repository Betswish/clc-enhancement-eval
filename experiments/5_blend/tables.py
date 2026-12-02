"""Tables of Sec. 5.3 (BLEnD), printed from a results directory (layout: blend.py). CPU, seconds.

  table 9    CLC on BLEND after DCO: BERTScore and cosine similarity (CosSim, BAAI/bge-m3) between the English and
             the target-language response to the same question;
  table 10   BLEND accuracy (soft exact match) after DCO, English (Acc. EN) and non-English (Acc. Non);
  text       the numbers quoted in Sec. 5.3: ranges of the changes, the share of generic ("it depends") answers and
             the number of settings in which English and target-language responses match the same gold answer more
             often after DCO;
  table 14   candidates for App. A.1, Table 14 (Qwen2.5, DCO on BMLAMA): the first question per pair and direction on
             which the English and target-language responses match the same gold answer only after DCO.

    python experiments/5_blend/tables.py [--results_dir results] [--tables 9 10 text 14]

Rows are post-training datasets (DCO, bilingual en-X models for the pairs shared with BLEnD); values are the base
model's and arrows the change after DCO. A setting is one target country of an en-X pair (Spain and Mexico for es,
the two Koreas for ko): similarities average its comparisons with the UK and the US English responses, and the
tables average all settings of a dataset. English accuracy averages UK and US, and, after DCO, the en-X models.
"--": run missing from the results directory.
"""
import argparse
import re

import numpy as np

import exact_match
from blend import COUNTRIES, ENGLISH, countries, language_name, load, run_dir, targets
from clc.config import DATASETS, MODEL_LABELS, TRAINING_DATASETS

MODELS = ("qwen", "gemma", "aya")
METHOD = "dco_bi"
# Generic answers that defer to the context ("it depends", "it varies", "local customs"), per response language.
HEDGE = {"English": r"\bdepend|\bvar(y|ies|ied)\b|\bdiffers?\b|local custom|no single|hard to say",
         "Chinese": r"取决于|因人而异|因地而异|视情况|不一定",
         "Korean": r"따라 다르|따라 달라|경우에 따라|다릅니다",
         "Arabic": r"يعتمد|يختلف",
         "Spanish": r"\bdepende|\bvar[ií]a|costumbres locales|no hay una (sola|única)",
         "Greek": r"εξαρτάται|διαφέρει|ποικίλλει",
         "Persian": r"بستگی|بسته به|متفاوت",
         "Indonesian": r"\btergantung|\bbervariasi|berbeda-beda"}


# ---------------------------------------------------------------- loading
class Run(dict):
    """{country: result file} of one run folder (missing folder: empty)."""

    def __init__(self, path):
        super().__init__({c: load(path / f"{c}.json") for c in COUNTRIES if (path / f"{c}.json").exists()})


def aligned(res: dict, key: str, ids: list[str]) -> list:
    """Per-question values of res[key] (e.g. "responses") in the order of `ids`."""
    pos = {qid: k for k, qid in enumerate(res["ids"])}
    values = res
    for part in key.split("."):
        values = values[part]
    return [values[pos[qid]] for qid in ids]


def load_runs(results_dir):
    """{model: (base run, {train dataset: {x: DCO en-x run}})}."""
    return {m: (Run(run_dir(results_dir, m)),
                {d: {x: Run(run_dir(results_dir, m, METHOD, d, x)) for x in targets(d)} for d in TRAINING_DATASETS})
            for m in MODELS}


def settings(xs: list[str]) -> list[tuple[str, str]]:
    """(x, target country) of every setting of a dataset's en-X pairs."""
    return [(x, c) for x in xs for c in countries(x)]


# ---------------------------------------------------------------- metrics
def accuracy(res: dict) -> float:
    """BLEnD's SEM-B of a result file: share of correct responses among the scored questions (%)."""
    return exact_match.accuracy(res["scores"])


def similarity(res: dict, english: str, metric: str) -> float:
    """Mean similarity (%) of a target-language file's responses to the English (`english`) ones."""
    values = res["similarity"][english][metric]
    return 100 * sum(values) / len(values)


def hedge_rate(responses: list[str], language: str) -> float:
    """Share (%) of responses with a generic answer."""
    pattern = re.compile(HEDGE[language])
    return 100 * sum(bool(pattern.search(r.lower())) for r in responses) / len(responses)


def same_answer(en: dict, x: dict) -> float:
    """Share (%) of questions on which both responses match the same gold answer (BLEnD's English match)."""
    a, b = en["scores"]["match_eng"], aligned(x, "scores.match_eng", en["ids"])
    return 100 * sum(u is not None and u.strip() != "" and u == v for u, v in zip(a, b)) / len(a)


def table9_cell(base: Run, dco: dict, xs: list[str], metric: str) -> tuple[float, float]:
    """(base value, change after DCO), averaged over settings and the two English countries."""
    b = np.mean([similarity(base[c], e, metric) for x, c in settings(xs) for e in ENGLISH])
    d = np.mean([similarity(dco[x][c], e, metric) for x, c in settings(xs) for e in ENGLISH])
    return b, d - b


def table10_cells(base: Run, dco: dict, xs: list[str]) -> tuple[float, float, float, float]:
    """(Acc. EN, its change, Acc. Non, its change)."""
    b_en = np.mean([accuracy(base[e]) for e in ENGLISH])
    d_en = np.mean([np.mean([accuracy(dco[x][e]) for e in ENGLISH]) for x in xs])
    b_x = np.mean([accuracy(base[c]) for _, c in settings(xs)])
    d_x = np.mean([accuracy(dco[x][c]) for x, c in settings(xs)])
    return b_en, d_en - b_en, b_x, d_x - b_x


def setting_scores(run: Run, c: str) -> dict:
    """Generic-answer rates, same-answer rate and accuracy of one setting (English: mean over UK and US)."""
    lang = language_name(c)
    return {"hedge_en": np.mean([hedge_rate(run[e]["responses"], "English") for e in ENGLISH]),
            "hedge_x": hedge_rate(run[c]["responses"], lang),
            "same": np.mean([same_answer(run[e], run[c]) for e in ENGLISH]),
            "acc_en": np.mean([accuracy(run[e]) for e in ENGLISH]), "acc_x": accuracy(run[c])}


# ---------------------------------------------------------------- printing
def arrow(delta: float) -> str:
    return f"{'↑' if delta >= 0 else '↓'}{abs(delta):.2f}"


def complete(base: Run, dco: dict, xs: list[str], key: str) -> bool:
    """Does every file of a table cell exist and hold `key` (similarity: target-language files only)?"""
    needed = [(base, c) for c in ENGLISH] + [(base, c) for _, c in settings(xs)]
    needed += [(dco[x], c) for x in xs for c in ENGLISH] + [(dco[x], c) for x, c in settings(xs)]
    return all(c in run and (key in run[c] or (key == "similarity" and COUNTRIES[c] == "en")) for run, c in needed)


def print_rows(title: str, columns: list[str], rows: list[list[str]]):
    print(title)
    print(f"{'Post-training data':<20}" + "".join(f"{c:>17}" for c in columns))
    for row in rows:
        print(f"{row[0]:<20}" + "".join(f"{c:>17}" for c in row[1:]))
    print()


def print_table9(runs):
    rows = []
    for d in TRAINING_DATASETS:
        row = [DATASETS[d].label]
        for m in MODELS:
            base, dco = runs[m][0], runs[m][1][d]
            if not complete(base, dco, targets(d), "similarity"):
                row += ["--", "--"]
                continue
            for metric in ("bertscore", "cosine"):
                b, delta = table9_cell(base, dco, targets(d), metric)
                row.append(f"{b:.2f} {arrow(delta)}")
        rows.append(row)
    columns = [f"{MODEL_LABELS[m]} {k}" for m in MODELS for k in ("BERTScore", "CosSim")]
    print_rows("Table 9: CLC on BLEND after DCO (base model; arrow: change after DCO)", columns, rows)


def print_table10(runs):
    rows = []
    for d in TRAINING_DATASETS:
        row = [DATASETS[d].label]
        for m in MODELS:
            base, dco = runs[m][0], runs[m][1][d]
            if not complete(base, dco, targets(d), "scores"):
                row += ["--", "--"]
                continue
            b_en, d_en, b_x, d_x = table10_cells(base, dco, targets(d))
            row += [f"{b_en:.2f} {arrow(d_en)}", f"{b_x:.2f} {arrow(d_x)}"]
        rows.append(row)
    columns = [f"{MODEL_LABELS[m]} {k}" for m in MODELS for k in ("Acc. EN", "Acc. Non")]
    print_rows("Table 10: accuracy on BLEND after DCO (base model; arrow: change after DCO)", columns, rows)


def print_text(runs):
    """The numbers of the Sec. 5.3 text."""
    deltas = {"bertscore": [], "cosine": [], "acc_x": []}
    rows = []
    for d in TRAINING_DATASETS:
        for m in MODELS:
            base, dco = runs[m][0], runs[m][1][d]
            if complete(base, dco, targets(d), "similarity"):
                for metric in ("bertscore", "cosine"):
                    deltas[metric].append((table9_cell(base, dco, targets(d), metric)[1], d, m))
            if not complete(base, dco, targets(d), "scores"):
                continue
            deltas["acc_x"].append((table10_cells(base, dco, targets(d))[3], d, m))
            for x, c in settings(targets(d)):
                rows.append((setting_scores(base, c), setting_scores(dco[x], c)))
    print("Sec. 5.3 (text)")
    if deltas["cosine"]:
        cos = sorted(deltas["cosine"])
        bs = deltas["bertscore"]
        print(f"  CosSim change: {cos[0][0]:+.2f} ({DATASETS[cos[0][1]].label}, {MODEL_LABELS[cos[0][2]]}) to "
              f"{cos[-1][0]:+.2f} ({DATASETS[cos[-1][1]].label}, {MODEL_LABELS[cos[-1][2]]})")
        print(f"  BERTScore rises in {sum(v > 0 for v, _, _ in bs)} of {len(bs)} (dataset, model) cells; falls: " +
              (", ".join(f"{DATASETS[d].label} {MODEL_LABELS[m]} {v:+.2f}" for v, d, m in bs if v <= 0) or "none"))
    if deltas["acc_x"]:
        v, d, m = min(deltas["acc_x"])
        print(f"  largest Acc. Non drop: {v:+.2f} ({MODEL_LABELS[m]}, {DATASETS[d].label})")
    if rows:
        mean = lambda i, k: np.mean([r[i][k] for r in rows])
        print(f"  generic answers, base -> DCO ({len(rows)} settings): English {mean(0, 'hedge_en'):.1f}% -> "
              f"{mean(1, 'hedge_en'):.1f}%, non-English {mean(0, 'hedge_x'):.1f}% -> {mean(1, 'hedge_x'):.1f}%")
        print(f"  same gold answer in English and the target language: {mean(0, 'same'):.2f}% -> "
              f"{mean(1, 'same'):.2f}%, higher after DCO in {sum(r[1]['same'] > r[0]['same'] for r in rows)} "
              f"of {len(rows)} settings")
    print()


def examples(base: Run, dco: dict, xs: list[str], english: str = "US") -> list[dict]:
    """First question per (setting, direction) on which the English (`english`) and target-language responses
    match the same gold answer after DCO but not before. Direction: which response took over the other's answer."""
    out = []
    for x, c in settings(xs):
        b_en, b_x, d_en, d_x = base[english], base[c], dco[x][english], dco[x][c]
        ids = b_en["ids"]
        cols = [b_en["scores"]["match_eng"], aligned(b_x, "scores.match_eng", ids),
                aligned(d_en, "scores.match_eng", ids), aligned(d_x, "scores.match_eng", ids)]
        seen = set()
        for k, (be, bx, de, dx) in enumerate(zip(*cols)):
            if not de or de != dx or (be and be == bx):
                continue
            direction = "English took the target's answer" if de == bx else \
                "target took the English answer" if dx == be else "both changed"
            if direction in seen:
                continue
            seen.add(direction)
            out.append({"pair": f"en-{x}", "country": c, "id": ids[k], "question": b_en["questions"][k],
                        "direction": direction, "base": (b_en["responses"][k], aligned(b_x, "responses", ids)[k]),
                        "dco": (d_en["responses"][k], aligned(d_x, "responses", ids)[k]), "gold": de})
    return out


def print_examples(runs):
    base, dco = runs["qwen"][0], runs["qwen"][1]["bmlama"]
    print("Table 14 candidates (Qwen2.5, DCO on BMLAMA, English = US): base English / target -> DCO English / target")
    if not complete(base, dco, targets("bmlama"), "scores"):
        print("  --\n")
        return
    short = lambda s: repr(s if len(s) <= 50 else s[:47] + "...")
    for e in examples(base, dco, targets("bmlama")):
        print(f"  {e['pair']} ({e['country']}) {e['id']} {e['question']!r} [{e['direction']}; gold: {e['gold']}]\n"
              f"      {short(e['base'][0])} / {short(e['base'][1])} -> {short(e['dco'][0])} / {short(e['dco'][1])}")
    print()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results_dir", default="results")
    p.add_argument("--tables", nargs="+", default=["9", "10", "text", "14"], choices=["9", "10", "text", "14"])
    args = p.parse_args()
    runs = load_runs(args.results_dir)
    printers = {"9": print_table9, "10": print_table10, "text": print_text, "14": print_examples}
    for t in args.tables:
        printers[t](runs)


if __name__ == "__main__":
    main()
