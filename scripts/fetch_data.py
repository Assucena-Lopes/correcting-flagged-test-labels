import argparse
import hashlib
import shutil
import sys
import tarfile
import urllib.request
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from flagged_review.core import DATA

RELEASE = "https://github.com/Assucena-Lopes/correcting-flagged-test-labels/releases/download/v1.0-dami-submission"
ASSETS = {
    "test_sets.tar.gz": "21eebb0fc227d3df8ad772cee6c03f258518a93725eff7b1cd69619f49d272f2",
    "pilot_posteriors.tar.gz": "bf2ebef6a9e778ecda0cf6bcd137d1809ac8b09050ec17089d228eb8fa307c7d",
    "embeddings.tar.gz": "53821f083421c555e323cea6aeba34af3363476a57785c8bfc1ca489d473219f",
}
GOEMOTIONS = "https://storage.googleapis.com/gresearch/goemotions/data/full_dataset/goemotions_{}.csv"
RAW = {
    "goemotions/goemotions_1.csv": (GOEMOTIONS.format(1), "cac049036bad5d68d1081f72b65f2cc51e4df82af05e3e22cfa747051cac1af3"),
    "goemotions/goemotions_2.csv": (GOEMOTIONS.format(2), "f699ecc5aa425c1720c1d02475f1e41815244b680bd75b282eb770d2c76cd84d"),
    "goemotions/goemotions_3.csv": (GOEMOTIONS.format(3), "467f1e7191af00f2e76cc7f425885c2dc304bea8aff284b10e8c460d22f2e1af"),
    "mhs/measuring-hate-speech.parquet": ("https://huggingface.co/datasets/ucberkeley-dlab/measuring-hate-speech/resolve/main/measuring-hate-speech.parquet",
                                          "6819525ce61bc24344df9fc3f7bf48270b31038273cc27c67fc225b51433b0e1"),
    "coco/synonyms.txt": ("https://raw.githubusercontent.com/LisaAnne/Hallucination/master/data/synonyms.txt",
                          "b685537b36fe21b791c87151b96a991ceb582edff19f3da204dcc7a7905502f2"),
    "dices/dices_350.csv": ("https://raw.githubusercontent.com/google-research-datasets/dices-dataset/main/350/diverse_safety_adversarial_dialog_350.csv",
                            "63cb8620eb04e64957f9e45b1f7cb3d079c4eed8e8b28909f46e0b7038ce4301"),
    "coco/annotations_trainval2017.zip": ("http://images.cocodataset.org/annotations/annotations_trainval2017.zip",
                                          "113a836d90195ee1f884e704da6304dfaaecff1f023f49b6ca93c4aaae470268"),
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def download(url, path, digest):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists() or sha256(path) != digest:
        print(f"downloading {url}", flush=True)
        with urllib.request.urlopen(url) as r, open(path, "wb") as f:
            shutil.copyfileobj(r, f)
    if sha256(path) != digest:
        raise SystemExit(f"checksum mismatch for {path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("what", nargs="+", choices=["test_sets", "pilot_posteriors", "embeddings", "raw"])
    args = parser.parse_args()
    for name in args.what:
        if name == "raw":
            for target, (url, digest) in RAW.items():
                download(url, DATA / "raw" / target, digest)
            with zipfile.ZipFile(DATA / "raw" / "coco" / "annotations_trainval2017.zip") as z:
                for member in ("annotations/instances_train2017.json", "annotations/captions_train2017.json"):
                    z.extract(member, DATA / "raw" / "coco")
            continue
        if (DATA / name).is_dir() and any((DATA / name).iterdir()):
            print(f"{name} already in {DATA / name}", flush=True)
            continue
        archive = DATA / f"{name}.tar.gz"
        download(f"{RELEASE}/{name}.tar.gz", archive, ASSETS[f"{name}.tar.gz"])
        with tarfile.open(archive) as t:
            t.extractall(DATA, filter="data")
        archive.unlink()
        print(f"{name} ready in {DATA / name}", flush=True)


if __name__ == "__main__":
    main()
