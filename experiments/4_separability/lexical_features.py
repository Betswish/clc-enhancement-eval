"""Lexical features of the GEOMLAMA probe questions: TF-IDF and Word2Vec (Sec. 5.2, Table 8 and Figure 3). CPU.

Both are fitted on the probe prompts of the pair (English and target language together):
- TF-IDF: word unigrams (scikit-learn's default token pattern, lower-cased), sublinear term frequency, l2 norm,
  at most 20,000 terms;
- Word2Vec: 300-d skip-gram (window 5, min_count 1, 30 epochs, one worker, seed 13) trained on the prompts, tokens
  `<mask>` and `\\w+` of the lower-cased prompt; a prompt is the mean of its token vectors.
Writes results/separability/{tfidf,word2vec}/en-<x>.npz in the format of extract_features.py (one "layer", 0):
the concatenated [English; target] vectors.

    python experiments/4_separability/lexical_features.py [--pairs zh hi fa sw]
"""
import argparse
import re

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from separability import LEXICAL, PAIRS, SEED, combine, features_path, read_items, save_features, text


def tfidf_vectors(en: list[str], x: list[str]) -> tuple[np.ndarray, np.ndarray]:
    vectorizer = TfidfVectorizer(analyzer="word", ngram_range=(1, 1), max_features=20000, min_df=1, lowercase=True,
                                 sublinear_tf=True, norm="l2")
    vectorizer.fit(en + x)
    return tuple(vectorizer.transform(t).astype(np.float32).toarray() for t in (en, x))


def tokens(prompt: str) -> list[str]:
    """Word2Vec tokens of a prompt: <mask> and the words (\\w+) of the lower-cased text."""
    return re.findall(r"<mask>|\w+", text(prompt.lower()), flags=re.UNICODE)


def mean_vectors(token_lists: list[list[str]], wv) -> np.ndarray:
    """Mean of the in-vocabulary token vectors of each text (zero vector if there is none)."""
    rows = []
    for toks in token_lists:
        known = [t for t in toks if t in wv]
        vec = np.vstack([np.asarray(wv[t], dtype=np.float32) for t in known]).mean(axis=0) if known \
            else np.zeros(wv.vector_size, dtype=np.float32)
        rows.append(vec.astype(np.float32))
    return np.vstack(rows)


def word2vec_vectors(en: list[str], x: list[str], seed: int = SEED) -> tuple[np.ndarray, np.ndarray]:
    from gensim.models import Word2Vec

    en_tok, x_tok = [tokens(t) for t in en], [tokens(t) for t in x]
    model = Word2Vec(sentences=[s for s in en_tok + x_tok if s], vector_size=300, window=5, min_count=1, sg=1,
                     workers=1, seed=seed, epochs=30)
    return mean_vectors(en_tok, model.wv), mean_vectors(x_tok, model.wv)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pairs", nargs="+", default=list(PAIRS), help="target languages")
    parser.add_argument("--data_dir", default="data")
    parser.add_argument("--results_dir", default="results")
    args = parser.parse_args()
    vectors = {"tfidf": tfidf_vectors, "word2vec": word2vec_vectors}
    for lang in args.pairs:
        items = read_items(args.data_dir, lang)
        en, x = [text(it["prompt_en"]) for it in items], [text(it["prompt_x"]) for it in items]
        for kind in LEXICAL:
            X = combine(*vectors[kind](en, x))
            path = features_path(args.results_dir, kind, lang)
            save_features(path, items, {0: X})
            print(f"en-{lang} {kind}: {X.shape[1]} features -> {path}")


if __name__ == "__main__":
    main()
