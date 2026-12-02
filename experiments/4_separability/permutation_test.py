"""ROC-AUC of the separability probes and their topic-level permutation test (Sec. 5.2, Table 8; App. A, Significance
testing). CPU, about 1 h on 16 cores for the paper's 32 settings.

For each en-X pair and representation (hidden states of the middle and last layer, TF-IDF, Word2Vec): the ROC-AUC
of the pooled out-of-fold probe scores (folds split by topic), averaged over 10 fold assignments; then the same
evaluation is rerun 200 times with the labels randomly reassigned to topics (the number of answer-divergent topics
fixed), and p = (1 + k) / 201, where k runs reach at least the observed ROC-AUC. Permutation i of a layer draws from
np.random.default_rng([layer, i]) (lexical features: layer 0). Writes results/separability/probe_auc.json for
tables.py.

    python experiments/4_separability/permutation_test.py [--results_dir results] [--n_perm 200]
"""
import argparse
import json
from pathlib import Path

import numpy as np

from separability import (COMBINATIONS, LEXICAL, N_PERM, PAIRS, REPEATS, features_path, load_features,
                          permutation_test, table_layers)

REPRESENTATIONS = ("qwen", "gemma", "aya", *LEXICAL)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results_dir", default="results")
    parser.add_argument("--pairs", nargs="+", default=list(PAIRS), help="target languages")
    parser.add_argument("--representations", nargs="+", default=list(REPRESENTATIONS))
    parser.add_argument("--combination", default="concat", choices=COMBINATIONS)
    parser.add_argument("--n_perm", type=int, default=N_PERM)
    parser.add_argument("--repeats", type=int, default=REPEATS, help="fold assignments averaged per ROC-AUC")
    parser.add_argument("--n_jobs", type=int, default=-1)
    parser.add_argument("--out", default=None, help="default: <results_dir>/separability/probe_auc.json")
    args = parser.parse_args()
    out = Path(args.out or Path(args.results_dir) / "separability" / "probe_auc.json")

    rows = []
    print(f"{'pair':<7}{'repr.':<10}{'topics c/d':>11}{'layer':>7}{'AUC':>7}{'null mean':>10}{'null 95%':>9}{'p':>7}")
    for lang in args.pairs:
        for rep in args.representations:
            path = features_path(args.results_dir, rep, lang)
            if not path.exists():
                print(f"en-{lang:<4}{rep:<10}(no features: {path})")
                continue
            y, concepts, layers = load_features(path, args.combination)
            topics = [len(np.unique(concepts[y == k])) for k in (0, 1)]
            for position, layer in table_layers(list(layers)).items():
                auc, null, p = permutation_test(layers[layer], y, concepts, args.n_perm, seed=layer,
                                                repeats=args.repeats, n_jobs=args.n_jobs)
                rows.append({"pair": f"en-{lang}", "representation": rep, "position": position, "layer": layer,
                             "combination": args.combination, "topics_convergent": topics[0],
                             "topics_divergent": topics[1], "auc": auc, "null_mean": float(null.mean()),
                             "null_q95": float(np.quantile(null, 0.95)), "p": p, "n_perm": args.n_perm,
                             "repeats": args.repeats})
                print(f"en-{lang:<4}{rep:<10}{f'{topics[0]}/{topics[1]}':>11}{layer:>7}{auc:7.3f}{null.mean():10.3f}"
                      f"{np.quantile(null, 0.95):9.3f}{p:7.3f}", flush=True)
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_text(json.dumps(rows, indent=1))  # after every setting, so a long run can be inspected
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
