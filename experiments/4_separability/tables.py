"""Table 8 (Sec. 5.2): ROC-AUC of linear probes distinguishing answer-convergent from answer-divergent GEOMLAMA
questions on held-out topics, from concatenated English and target-language features; † = significant (p < 0.05,
topic-level permutation test). Also prints the p-values and the summary numbers of the Sec. 5.2 text.

    python experiments/4_separability/tables.py [--results_dir results]

Reads results/separability/probe_auc.json (permutation_test.py); "--" = setting missing.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from clc.config import MODEL_LABELS
from clc.report import show

ALPHA = 0.05
HIDDEN = ("qwen", "gemma", "aya")
COLUMNS = [(m, pos) for m in HIDDEN for pos in ("mid", "last")] + [("tfidf", "lexical"), ("word2vec", "lexical")]
HEADER = [f"{MODEL_LABELS[m]} {pos.capitalize()}" for m in HIDDEN for pos in ("mid", "last")] + ["TF-IDF", "W2V"]


def cell(row: dict | None) -> str:
    """ROC-AUC with † if significant."""
    return "--" if row is None else f"{row['auc']:.2f}" + ("†" if row["p"] < ALPHA else "")


def summary(results: dict, pairs: list[str]) -> None:
    """The numbers quoted in the Sec. 5.2 text."""
    hidden = [results[(p, m, pos)] for p in pairs for m in HIDDEN for pos in ("mid", "last") if (p, m, pos) in results]
    if hidden:
        aucs = [r["auc"] for r in hidden]
        print(f"Hidden states: mean ROC-AUC {np.mean(aucs):.2f} ({min(aucs):.2f}-{max(aucs):.2f}), significant in "
              f"{sum(r['p'] < ALPHA for r in hidden)} of {len(hidden)} settings")
    for rep, name in (("tfidf", "TF-IDF"), ("word2vec", "W2V")):
        rows = {p: results[(p, rep, "lexical")] for p in pairs if (p, rep, "lexical") in results}
        if rows:
            aucs = [r["auc"] for r in rows.values()]
            sig = [p for p, r in rows.items() if r["p"] < ALPHA]
            print(f"{name}: ROC-AUC {min(aucs):.2f}-{max(aucs):.2f}, significant for {', '.join(sig) or 'none'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results_dir", default="results")
    args = parser.parse_args()
    rows = json.loads((Path(args.results_dir) / "separability" / "probe_auc.json").read_text())
    results = {(r["pair"], r["representation"], r["position"]): r for r in rows}
    pairs = [f"en-{x}" for x in ("zh", "hi", "fa", "sw")]
    layers = {m: "/".join(str(results[(p, m, pos)]["layer"]) for pos in ("mid", "last"))
              for m in HIDDEN for p in pairs if all((p, m, pos) in results for pos in ("mid", "last"))}
    combination = {r["combination"] for r in rows}
    print("Table 8: ROC-AUC of linear probes (answer-convergent vs. answer-divergent GEOMLAMA questions, held-out "
          f"topics; features: {'/'.join(sorted(combination))}); † = p < {ALPHA} (topic-level permutation test).")
    print("Mid/Last layers: " + ", ".join(f"{MODEL_LABELS[m]} {v}" for m, v in layers.items()))
    show([["Pair"] + HEADER] + [[p] + [cell(results.get((p, *c))) for c in COLUMNS] for p in pairs], left=1)
    print()
    print("p-values (permutation test):")
    show([["Pair"] + HEADER] + [[p] + [f"{results[(p, *c)]['p']:.3f}" if (p, *c) in results else "--"
                                       for c in COLUMNS] for p in pairs], left=1)
    print()
    summary(results, pairs)


if __name__ == "__main__":
    main()
