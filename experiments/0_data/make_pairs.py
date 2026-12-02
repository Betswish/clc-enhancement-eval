"""DCO training pairs (Sec. 3.3; App. A, Training details and Table 15): bilingual en-X and joint-language.

    data/pairs/<dataset>/en-<x>.json   one pair per training question and visit: 5,000 per en-X pair
                                       (XCSQA: 800 questions x 7 visits = 5,600)
    data/pairs/<dataset>/joint.json    30,000 pairs (XCSQA: 24,000), each with a language pair drawn from all pairs

Each pair holds a question in two languages and two candidates at the same positions; DCO labels the pair with the
reference model's probabilities at training time. MAPO, LIDR and CALM build their preference data from model
predictions on the training split instead (methods/).

    python experiments/0_data/make_pairs.py [--data_dir data] [--datasets bmlama mmmlu xcsqa]
"""
import argparse
import json

from clc.config import DATASETS
from clc.data import load_rows, pairs_path, sample_pairs


def write(path, pairs):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(pairs, f, ensure_ascii=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data_dir", default="data")
    parser.add_argument("--datasets", nargs="+", default=["bmlama", "mmmlu", "xcsqa"])
    args = parser.parse_args()
    for name in args.datasets:
        d = DATASETS[name]
        rows = {lang: load_rows(name, lang) for lang in d.langs}
        for x in d.langs[1:]:
            write(pairs_path(args.data_dir, name, f"en-{x}"), sample_pairs(rows, ["en", x], d.n_train, d.n_pairs))
        joint = sample_pairs(rows, list(d.langs), d.n_train, d.n_pairs_joint)
        write(pairs_path(args.data_dir, name, "joint"), joint)
        print(f"{name}: {len(d.langs) - 1} x {d.n_pairs} bilingual pairs, {len(joint)} joint pairs")


if __name__ == "__main__":
    main()
