"""BLEnD's soft exact match (Myung et al., 2024; github.com/nlee0212/BLEnD, evaluation/exact_match.py), the BLEND
accuracy of Sec. 3.4 and Table 10 (App. A.1, "BLEND scoring"), restricted to the eight languages of Sec. 5.3.

A response counts as correct if every token of an annotated answer appears among the response's tokens, after
language-specific lemmatization or segmentation, lowercasing and removal of acute accents and punctuation tokens.
The annotation groups are tried in order of their vote count; within a group the target-language answers first,
then their English translations. Questions that several annotators marked as unanswerable are excluded.

Tools (versions of BLEnD's requirements.txt, see requirements.txt): spaCy en_core_web_sm (English), Spark NLP
lemma_es (Spanish), jieba (Chinese), KoNLPy Okt (Korean), Qalsadi (Arabic), hazm (Persian), nlp-id (Indonesian),
CLTK grc/odyCy (Greek). As in BLEnD's code, Qalsadi's `lemmatize` returns the lemma of the first word only, as a
string, which the token comparison then reads character by character.
"""
import re
import unicodedata as ud
from functools import lru_cache
from string import punctuation
from typing import Callable

ACUTE = {ord("\N{COMBINING ACUTE ACCENT}"): None}
Tokenizer = Callable[[str], list[str]]


# ---------------------------------------------------------------- response preprocessing
def delete_prompt_from_answer(text: str, prompt: str) -> str:
    """Remove an echoed prompt and a leading "<word>:" whose word occurs in the prompt (e.g. "Answer:"); unify CJK
    punctuation and lowercase."""
    text = text.replace(prompt, "").replace("：", ":").replace("、", ",").replace("，", ",").replace("。", ".").lower()
    prompt = prompt.replace("：", ":").replace("、", ",").replace("，", ",").replace("。", ".").lower()
    match = re.findall(r"^(\w+:)\s", text)
    extracted = ""
    for m in match:
        if len(m) > len(extracted) and m.replace(":", "") in prompt:
            extracted = m
    if match:
        return text.replace(extracted, "").strip()
    return text.strip()


def extract_answer(response: str | None, prompt: str) -> str | None:
    """The response text that is matched against the annotations."""
    if response is None:
        return None
    return delete_prompt_from_answer(response, prompt).strip(".").lower()


def is_excluded(item: dict) -> bool:
    """BLEnD excludes questions that >= 3 annotators found unanswerable or >= 5 could not answer, and questions
    without annotated answers."""
    idks = item["idks"]
    return idks["no-answer"] + idks["not-applicable"] >= 3 or idks["idk"] >= 5 or len(item["annotations"]) == 0


# ---------------------------------------------------------------- language tools
@lru_cache(maxsize=None)
def tokenizer(language: str) -> Tokenizer:
    """Language-specific tokens of a text (BLEnD's lemma_check), loaded once per language."""
    if language == "English":
        import spacy

        nlp = spacy.load("en_core_web_sm")
        return lambda text: [token.lemma_ for token in nlp(text)]
    if language == "Chinese":
        import jieba

        return lambda text: list(jieba.cut(text))
    if language == "Korean":
        from konlpy.tag import Okt

        okt = Okt()
        return lambda text: okt.morphs(" ".join([w for w, p in okt.pos(text) if p != "Josa"]), stem=True)
    if language == "Spanish":
        return _spark_lemmatizer("es")
    if language == "Arabic":
        from qalsadi.lemmatizer import Lemmatizer

        return Lemmatizer().lemmatize  # lemma of the first word, a string
    if language == "Persian":
        from hazm import Lemmatizer

        lemmatizer = Lemmatizer()
        return lambda text: [lemmatizer.lemmatize(term) for term in text.split()]
    if language == "Indonesian":
        from nlp_id.lemmatizer import Lemmatizer

        lemmatizer = Lemmatizer()
        return lambda text: lemmatizer.lemmatize(text).split()
    if language == "Greek":
        from cltk import NLP
        from cltk.embeddings.embeddings import Word2VecEmbeddings

        Word2VecEmbeddings(iso_code="grc", interactive=False)  # fetch the pipeline's embeddings without a prompt
        nlp = NLP(language="grc", suppress_banner=True)
        return lambda text: nlp.analyze(text=text).lemmata
    raise ValueError(f"no tokenizer for {language}")


def _spark_lemmatizer(lang: str) -> Tokenizer:
    """Spark NLP pretrained lemmatizer (needs Java; the model is downloaded on first use)."""
    import sparknlp
    from pyspark.ml import Pipeline
    from sparknlp.annotator import LemmatizerModel, Tokenizer as SparkTokenizer
    from sparknlp.base import DocumentAssembler, LightPipeline

    spark = sparknlp.start()
    stages = [DocumentAssembler().setInputCol("text").setOutputCol("document"),
              SparkTokenizer().setInputCols(["document"]).setOutputCol("token"),
              LemmatizerModel.pretrained("lemma", lang).setInputCols(["token"]).setOutputCol("lemma")]
    pipeline = LightPipeline(Pipeline(stages=stages).fit(spark.createDataFrame([[""]]).toDF("text")))
    return lambda text: [lemma.result for lemma in pipeline.fullAnnotate(text)[0]["lemma"]]


@lru_cache(maxsize=200_000)
def normalized_tokens(text: str, language: str) -> tuple[str, ...]:
    """Tokens lowercased and stripped of acute accents; punctuation and empty tokens dropped."""
    return tuple(normalize(tokenizer(language)(text)))


def normalize(tokens) -> list[str]:
    return [ud.normalize("NFD", t).translate(ACUTE).lower() for t in tokens if t not in punctuation and t != ""]


# ---------------------------------------------------------------- matching
def lemma_check(answer: str, response: str, language: str, tokens=normalized_tokens) -> bool:
    """Does `response` contain the annotated `answer`: as a substring (also with hyphens and spaces swapped), or
    with all of the answer's normalized tokens among the response's?"""
    if answer in response or answer.replace("-", " ") in response or answer.replace(" ", "-") in response:
        return True
    response_tokens = tokens(response, language)
    return all(t in response_tokens for t in tokens(answer, language))


def match(response: str | None, groups: list[dict], language: str, check=lemma_check) -> tuple:
    """(binary, weight, matched target-language answer, matched English answer) of one response. weight = votes of
    the matched group / votes of the top group. A target-language match reports its group's first English answer
    ("" for the four groups of the data without English answers, on which BLEnD's code fails; no response of the
    paper's runs matched them)."""
    if response and groups:
        max_vote = groups[0]["count"]
        for group in groups:
            if language != "English":
                for a in group["answers"]:
                    if check(a, response, language):
                        english = group["en_answers"][0] if group["en_answers"] else ""
                        return 1, group["count"] / max_vote, a, english
            for a in group["en_answers"]:
                if check(a, response, "English"):
                    return 1, group["count"] / max_vote, "", a
    return 0, 0, "", ""


def soft_exact_match(language: str, annotations: dict, ids: list[str], responses: list[str],
                     prompts: list[str], check=lemma_check) -> dict[str, list]:
    """Per-question scores of one country's responses: {binary, weight, match_ori, match_eng}, None where the
    question is excluded. Accuracy (BLEnD's SEM-B) = mean of `binary` over the scored questions."""
    if set(ids) != set(annotations):
        raise ValueError("responses and annotations cover different questions")
    scores = {"binary": [], "weight": [], "match_ori": [], "match_eng": []}
    for qid, response, prompt in zip(ids, responses, prompts):
        item = annotations[qid]
        if is_excluded(item):
            values = (None, None, None, None)
        else:
            values = match(extract_answer(response, prompt), item["annotations"], language, check)
        for key, value in zip(scores, values):
            scores[key].append(value)
    return scores


def accuracy(scores: dict[str, list]) -> float:
    """Share of correct responses among the scored questions, in %."""
    values = [b for b in scores["binary"] if b is not None]
    return 100 * sum(values) / len(values)
