"""Put the country-free BLEnD files of Sec. 5.3 into data/BLEND/ and check that they are the ones used for the paper.

BLEnD (Myung et al., 2024; CC BY-SA 4.0) asks each question about a named country ("... in the UK?"). The paper uses
the questions with the country mention removed, BLEnD's prompt templates (with the instruction and the question
separated by a space in the translated templates) and annotations in which countries that share a language
(UK/US, Spain/Mexico, South/North Korea) pool their answers for the questions that read the same once the country is
removed. These files cannot be rebuilt from BLEnD's release by a script; this step downloads them from the Hugging
Face dataset JRQi/BLEnD-no-country (CC BY-SA 4.0), at the revision used for the paper, or copies them from a folder
laid out as

    <source>/questions/<Country>_questions.csv
    <source>/prompts/<Country>_prompts.csv
    <source>/annotations/<Country>_data.json

and checks every file against blend_data.sha256 (the 33 files of the eleven countries used).

    python experiments/5_blend/prepare_data.py [--data_dir data]
    python experiments/5_blend/prepare_data.py --source /path/to/blend_no_country [--data_dir data]
"""
import argparse
import hashlib
import shutil
from pathlib import Path

from blend import DATA_FOLDER

MANIFEST = Path(__file__).with_name("blend_data.sha256")
HF_REPO = "JRQi/BLEnD-no-country"
HF_REVISION = "cb1b5d7432ee7508866798a4eb51586974e44173"  # the files used for the paper


def manifest() -> dict[str, str]:
    """{relative path: sha256} of the paper's data files."""
    rows = [line.split() for line in MANIFEST.read_text().splitlines() if line.strip()]
    return {name: digest for digest, name in rows}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = p.add_mutually_exclusive_group()
    src.add_argument("--source", help="local folder with questions/, prompts/ and annotations/ (instead of the Hub)")
    src.add_argument("--hf_repo", default=HF_REPO, help="Hugging Face dataset repository with the same layout")
    p.add_argument("--revision", default=None, help=f"revision of --hf_repo (default for {HF_REPO}: the paper's)")
    p.add_argument("--data_dir", default="data")
    p.add_argument("--no_check", action="store_true", help="copy files that differ from the paper's")
    args = p.parse_args()

    files = manifest()
    if args.source:
        source = Path(args.source)
    else:
        from huggingface_hub import snapshot_download

        revision = args.revision or (HF_REVISION if args.hf_repo == HF_REPO else None)
        source = Path(snapshot_download(args.hf_repo, repo_type="dataset", revision=revision,
                                        allow_patterns=list(files)))
    out = Path(args.data_dir) / DATA_FOLDER
    mismatched = []
    for name, digest in files.items():
        if not (source / name).exists():
            raise SystemExit(f"missing {source / name}")
        if sha256(source / name) != digest:
            mismatched.append(name)
    if mismatched and not args.no_check:
        raise SystemExit(f"{len(mismatched)} files differ from the paper's (e.g. {mismatched[0]}); "
                         "pass --no_check to use them anyway")
    for name in files:
        (out / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source / name, out / name)
    print(f"{len(files)} files -> {out}" + (f" ({len(mismatched)} differ from the paper's)" if mismatched else ""))


if __name__ == "__main__":
    main()
