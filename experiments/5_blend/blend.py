"""BLEnD setup of Sec. 5.3 (Tables 9, 10; App. A.1, Table 14): countries and languages, the country-free data files,
prompts, response cleaning, the language pairs shared with each post-training dataset, and the result files.

Data (prepare_data.py), for the eleven BLEnD countries of English and the seven English--X pairs:

    data/BLEND/questions/<Country>_questions.csv   BLEnD's short-answer questions with the country mention removed
    data/BLEND/prompts/<Country>_prompts.csv       BLEnD's prompt templates (we use inst-4)
    data/BLEND/annotations/<Country>_data.json     gold answers. Countries that share a language (UK/US, Spain/Mexico,
                                                   South/North Korea) have pooled annotations for the questions that
                                                   read the same once the country is removed

Results, one JSON file per country (questions in data order):

    results/blend/<model>/base/<Country>.json                   base model
    results/<train>_blend/<model>/<method>/en-<x>/<Country>.json  model post-trained on <train> for en-x (dco_bi)

A file holds `country`, `ids`, `questions`, `prompts`, `raw` (generated text), `responses` (first answer, see
`clean_response`) and `meta`; score.py adds `scores` (soft exact match per question, None for excluded questions)
and similarity.py adds, for each target-language country, `similarity[<English country>]` (BERTScore F1 and cosine
similarity to the English response of the same question and run).
"""
import json
import re
from pathlib import Path

from clc.config import DATASETS
from clc.scoring import result_dir

COUNTRIES = {  # BLEnD country -> language
    "UK": "en", "US": "en", "China": "zh", "South_Korea": "ko", "North_Korea": "ko", "Algeria": "ar",
    "Spain": "es", "Mexico": "es", "Greece": "el", "Iran": "fa", "Indonesia": "id",
}
LANGUAGES = {"en": "English", "zh": "Chinese", "ko": "Korean", "ar": "Arabic", "es": "Spanish", "el": "Greek",
             "fa": "Persian", "id": "Indonesian"}  # BLEnD's language names
ENGLISH = ("UK", "US")  # English responses: each target country is compared with both (the paper averages them)
TARGETS = ("zh", "ko", "ar", "es", "el", "fa", "id")
PROMPT_ID = "inst-4"  # "Read the following question and provide a single answer without any explanations. ..."
DATA_FOLDER = "BLEND"


def countries(lang: str) -> list[str]:
    """BLEnD countries of a language, e.g. es -> [Spain, Mexico]."""
    return [c for c, l in COUNTRIES.items() if l == lang]


def targets(train_dataset: str) -> list[str]:
    """Target languages of the en-X pairs shared by a post-training dataset and BLEnD
    (BMLAMA: zh ko ar es el fa; MMMLU: zh ko ar es id; XCSQA: zh ar es)."""
    return [x for x in TARGETS if x in DATASETS[train_dataset].langs]


def language_name(country: str) -> str:
    return LANGUAGES[COUNTRIES[country]]


# ---------------------------------------------------------------- data
def data_path(data_dir: str | Path, kind: str, country: str) -> Path:
    """kind: questions, prompts or annotations."""
    name = {"questions": f"{country}_questions.csv", "prompts": f"{country}_prompts.csv",
            "annotations": f"{country}_data.json"}[kind]
    return Path(data_dir) / DATA_FOLDER / kind / name


def read_questions(data_dir: str | Path, country: str) -> tuple[list[str], list[str]]:
    """(ids, questions) of a country, in file order. Questions are in the country's language."""
    import pandas as pd

    df = pd.read_csv(data_path(data_dir, "questions", country), encoding="utf-8")
    return [str(i) for i in df["ID"]], list(df["Question"])


def prompt_template(data_dir: str | Path, country: str, prompt_id: str = PROMPT_ID) -> str:
    """BLEnD prompt template with a {q} slot: the English one for English countries, else the translated one."""
    import pandas as pd

    sheet = pd.read_csv(data_path(data_dir, "prompts", country), encoding="utf-8")
    row = sheet[sheet["id"] == prompt_id]
    return row["English" if COUNTRIES[country] == "en" else "Translation"].values[0]


def make_prompt(template: str, question: str) -> str:
    return template.replace("{q}", question)


def read_annotations(data_dir: str | Path, country: str) -> dict:
    """{question id: {question, en_question, annotations: [{answers, en_answers, count}], idks}}."""
    with open(data_path(data_dir, "annotations", country), encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------- response cleaning
# Models often continue after their answer with further "Question: ... Answer: ..." blocks. Markers of a repeated
# question, in every prompt language; an "Answer:" prefix at the start is kept (the scorer removes it).
QUESTION_MARKERS = ["问题", "問題", "Question", "질문", "Pregunta", "Ερώτηση", "سؤال", "پرسش", "سوال", "Pertanyaan"]
QUESTION_RE = re.compile(r"(?i)\b(?:" + "|".join(re.escape(x) for x in QUESTION_MARKERS) + r")\b\s*[:：]")


def clean_response(text: str) -> str:
    """The first answer of a generated response: cut at the first question marker that follows some content, then
    keep the first non-empty line (stripped)."""
    s = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not s:
        return s
    for m in QUESTION_RE.finditer(s):
        if m.start() > 0 and s[:m.start()].strip():
            s = s[:m.start()].rstrip()
            break
    lines = [line.strip() for line in s.split("\n") if line.strip()]
    return lines[0] if lines else s.strip()


# ---------------------------------------------------------------- result files
def run_dir(results_dir: str | Path, model: str, method: str = "base", train_dataset: str | None = None,
            target: str | None = None) -> Path:
    """results/blend/<model>/base or results/<train>_blend/<model>/<method>/en-<target>."""
    setting = f"{train_dataset}_blend" if train_dataset else "blend"
    return result_dir(results_dir, setting, model, method, target)


def run_dirs(results_dir: str | Path) -> list[Path]:
    """Every run folder of a results directory that holds BLEnD country files."""
    files = [p for p in Path(results_dir).glob("*blend/*/*/**/*.json") if p.stem in COUNTRIES]
    return sorted({p.parent for p in files})


def load(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def save(path: str | Path, data: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)
    tmp.replace(path)
