"""Cross-lingual similarity of BLEnD responses, the BLEND consistency of Sec. 3.4 and Table 9: BERTScore F1
(xlm-roberta-large, bert_score defaults: layer 17, no idf weighting or baseline rescaling) and the cosine
similarity of BAAI/bge-m3 sentence embeddings, between the English response (UK and US prompts) and the
target-language response to the same question, from the same model. A GPU is recommended; on a CPU, one run takes
minutes.

Adds `similarity` to every target-language country file of the results directory (blend.py) that has none:
    {"UK": {"bertscore": [...], "cosine": [...]}, "US": {...}}   one value per question, in the file's order

    python experiments/5_blend/similarity.py [--results_dir results] [--device cuda] [--overwrite]
"""
import argparse

from blend import COUNTRIES, ENGLISH, load, run_dirs, save

BERTSCORE_MODEL = "xlm-roberta-large"
EMBEDDING_MODEL = ("BAAI/bge-m3", "5617a9f61b028005a4858fdac845db406aefb181")  # (model, revision)


def cosine(a, b) -> list[float]:
    """Cosine similarity of paired embeddings, row by row."""
    from sentence_transformers import util

    return [util.cos_sim(a[i], b[i]).item() for i in range(len(a))]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results_dir", default="results")
    p.add_argument("--device", default=None, help="default: cuda if available")
    p.add_argument("--overwrite", action="store_true", help="recompute files that have similarities")
    args = p.parse_args()

    from bert_score import BERTScorer
    from sentence_transformers import SentenceTransformer

    scorer = BERTScorer(model_type=BERTSCORE_MODEL, device=args.device)
    encoder = SentenceTransformer(EMBEDDING_MODEL[0], revision=EMBEDDING_MODEL[1], device=args.device)
    encode = lambda texts: encoder.encode(texts, convert_to_tensor=True, show_progress_bar=False)
    for run in run_dirs(args.results_dir):
        files = {q.stem: q for q in sorted(run.glob("*.json")) if q.stem in COUNTRIES}
        english = {c: load(files[c]) for c in ENGLISH if c in files}
        english_embeddings = {}
        for country, path in files.items():
            if COUNTRIES[country] == "en":
                continue
            res = load(path)
            if "similarity" in res and not args.overwrite:
                continue
            res["similarity"] = {}
            target_embeddings = encode(res["responses"])
            for e, en in english.items():
                if e not in english_embeddings:
                    english_embeddings[e] = encode(en["responses"])
                pos = {qid: k for k, qid in enumerate(en["ids"])}
                take = [pos[qid] for qid in res["ids"]]  # the English response to each target question
                cands = [en["responses"][k] for k in take]
                _, _, f1 = scorer.score(cands, res["responses"])
                res["similarity"][e] = {"bertscore": f1.tolist(),
                                        "cosine": cosine(english_embeddings[e][take], target_embeddings)}
            save(path, res)
            means = {e: f"{100 * sum(s['bertscore']) / len(s['bertscore']):.2f}/"
                        f"{100 * sum(s['cosine']) / len(s['cosine']):.2f}" for e, s in res["similarity"].items()}
            print(f"{path}: BERTScore/CosSim {means}", flush=True)


if __name__ == "__main__":
    main()
