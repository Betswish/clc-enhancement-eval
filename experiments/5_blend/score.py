"""Score BLEnD responses with BLEnD's soft exact match (Sec. 3.4; Table 10; App. A.1, "BLEND scoring"). CPU only.

Adds `scores` to every country file of the results directory (results/*blend/..., see blend.py) that has none:
per question `binary` (1: matches an annotated answer), `weight` (votes of the matched answer / votes of the top
answer), `match_ori` (matched target-language answer) and `match_eng` (matched English answer, or the English
translation of the matched target-language answer); None for the questions BLEnD excludes.

    python experiments/5_blend/score.py [--results_dir results] [--data_dir data] [--overwrite]

The language tools are listed in requirements.txt. Spark NLP (Spanish) and KoNLPy (Korean) need Java (the paper's
scores: Java 11); Spark NLP's lemmatizer and CLTK's Greek models are downloaded on first use.
"""
import argparse

from blend import COUNTRIES, language_name, load, read_annotations, run_dirs, save
from exact_match import accuracy, soft_exact_match


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results_dir", default="results")
    p.add_argument("--data_dir", default="data")
    p.add_argument("--overwrite", action="store_true", help="re-score files that have scores")
    args = p.parse_args()

    annotations = {}
    for run in run_dirs(args.results_dir):
        for path in sorted(run.glob("*.json")):
            if path.stem not in COUNTRIES:
                continue
            res = load(path)
            if "scores" in res and not args.overwrite:
                continue
            country = path.stem
            if country not in annotations:
                annotations[country] = read_annotations(args.data_dir, country)
            res["scores"] = soft_exact_match(language_name(country), annotations[country], res["ids"],
                                             res["responses"], res["prompts"])
            save(path, res)
            print(f"{path}: accuracy {accuracy(res['scores']):.2f}", flush=True)


if __name__ == "__main__":
    main()
