"""Seed-0 train/test split of BMLAMA, MMMLU and XCSQA, plus the dev and fit splits (Sec. 3.1; App. A).

The split is over parallel questions: all language versions of a question are in the same split. Training questions:
5,000 (XCSQA: 800); the rest are test questions (BMLAMA 1,792, MMMLU 8,942, XCSQA 200). Writes, in the prompt + answer
format of the datasets' sampling revision:

    data/splits/<dataset>/test/<lang>.json   test questions
    data/splits/<dataset>/dev/<lang>.json    the last 200 training questions (choosing INCLINE's sigma, RTV's layers)
    data/splits/<dataset>/fit/<lang>.json    the first 300 training questions (fitting RTV's vectors)
    data/splits/<dataset>/ids.json           item ids of train / test / dev / fit, in file order

The scorer reads the same test questions from the cloze TSVs (download.py); this script checks that both formats have
the same number of items.

    python experiments/0_data/make_splits.py [--data_dir data]
"""
import argparse
import json

from clc.config import DATASETS
from clc.data import ids_path, load_rows, read_examples, split_ids, split_path


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data_dir", default="data")
    args = parser.parse_args()
    for name in ("bmlama", "mmmlu", "xcsqa"):
        d = DATASETS[name]
        rows = {lang: load_rows(name, lang) for lang in d.langs}
        n_items = len(rows["en"])
        for lang in d.langs:
            assert len(rows[lang]) == len(read_examples(args.data_dir, name, lang)) == n_items, f"{name}/{lang}"
        ids = split_ids(n_items, d.n_train)
        for split in ("test", "dev", "fit"):
            for lang in d.langs:
                path = split_path(args.data_dir, name, split, lang)
                path.parent.mkdir(parents=True, exist_ok=True)
                with open(path, "w", encoding="utf-8") as f:
                    json.dump([rows[lang][i] for i in ids[split]], f, ensure_ascii=True)
        with open(ids_path(args.data_dir, name), "w") as f:
            json.dump(ids, f)
        print(f"{name}: {n_items} questions, " + ", ".join(f"{k} {len(v)}" for k, v in ids.items()))


if __name__ == "__main__":
    main()
