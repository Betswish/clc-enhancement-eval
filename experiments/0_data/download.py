"""Download the cloze-format items of BMLAMA, MMMLU and XCSQA (Sec. 3.1; App. A, Table 11), the files scored for
every result in the paper, at the pinned dataset revisions of clc.config.

Writes data/BMLAMA17/<lang>.tsv, data/MMMLU/<lang>.tsv and data/XCSQA/<lang>.tsv.

    python experiments/0_data/download.py [--data_dir data]
"""
import argparse
import shutil
from pathlib import Path

from huggingface_hub import hf_hub_download

from clc.config import DATASETS


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data_dir", default="data")
    args = parser.parse_args()
    for name in ("bmlama", "mmmlu", "xcsqa"):
        d = DATASETS[name]
        out = Path(args.data_dir) / d.folder
        out.mkdir(parents=True, exist_ok=True)
        for lang in d.langs:
            path = hf_hub_download(d.hf_name, f"{lang}.tsv", repo_type="dataset", revision=d.cloze_revision)
            shutil.copyfile(path, out / f"{lang}.tsv")
        print(f"{name}: {len(d.langs)} languages -> {out}")


if __name__ == "__main__":
    main()
