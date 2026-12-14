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

RELEASE = "https://github.com/Assucena-Lopes/correcting-flagged-test-labels/releases/download/v1.6-dami-submission"
ASSETS = {
    "test_sets.tar.gz": "21eebb0fc227d3df8ad772cee6c03f258518a93725eff7b1cd69619f49d272f2",
    "pilot_posteriors.tar.gz": "bf2ebef6a9e778ecda0cf6bcd137d1809ac8b09050ec17089d228eb8fa307c7d",
    "embeddings.tar.gz": "52a147b80d2a87fcb49b4ae16a2049f8067f2133047e181513730d3848544764",
    "reversal_zone.tar.gz": "e41ddc2fa3c00205a543aa933f4eac19ea8042116362534afacec599e400ec2a",
    "public_test_sets.tar.gz": "abc09549ce9687c989e2ff9205e579b1b780fa1380e1a0c6071da349a77f0a80",
    "binary_test_sets.tar.gz": "caaec9e713f4da9e89dc3d2fdcb8028e27470e281db8039edd579412fabb52b3",
    "wiki_embeddings.tar.gz": "88ce5a7465053b50477bf41bb85dee7609df4bf8778d014db65e0cd2562e78db",
    "independent_models.tar.gz": "16fce6a54d8f9ad11c36ab0ea33882933c748418b4dd05d0249079ecc6d711b8",
    "pilot_positives.tar.gz": "3e39fe061b6c0a1bcf782bd0030fa2bd4deb998becc75bd3475b438d6102de21",
}
LABEL_ERRORS = "https://raw.githubusercontent.com/cleanlab/label-errors/main"
REAL = "https://raw.githubusercontent.com/google-research/reassessed-imagenet/master"
PUBLIC = {
    "cifar10/cifar10_test_set_original_labels.npy": (f"{LABEL_ERRORS}/original_test_labels/cifar10_test_set_original_labels.npy",
                                                     "8fba587d5b11011df52b2a20eb4a272eeaf20c2d162554059f714d4b78d23aed"),
    "cifar10/cifar10_mturk.json": (f"{LABEL_ERRORS}/mturk/cifar10_mturk.json", "81b2c16c9eee060d6cc2390f6bbce1e0e7be0a050574be5177c9428f3596b5b5"),
    "cifar10/cifar10_test_set_pyx.npy": (f"{LABEL_ERRORS}/cross_validated_predicted_probabilities/cifar10_test_set_pyx.npy",
                                         "c445b25cee680e3919b4bd81d230a5c7c2179ed556609d84e000ee046bb44b49"),
    "cifar10/cifar10h-counts.npy": ("https://raw.githubusercontent.com/jcpeterson/cifar-10h/master/data/cifar10h-counts.npy",
                                    "9b36b4550349af56c79083356312eb4af856cc5fd3caf1f669d40b9d0bbb69ff"),
    "imagenet/imagenet_val_set_original_labels.npy": (f"{LABEL_ERRORS}/original_test_labels/imagenet_val_set_original_labels.npy",
                                                      "02324a6ea2ebf9613c6bb5879aa945ae649fe3c422eb36164419c8ba3582df4d"),
    "imagenet/imagenet_val_set_index_to_filepath.json": (f"{LABEL_ERRORS}/dataset_indexing/imagenet_val_set_index_to_filepath.json",
                                                         "3289890d9df0484bacb4b519d460eb8dc2fbd009661f82ee8bbcce96e057f126"),
    "imagenet/imagenet_mturk.json": (f"{LABEL_ERRORS}/mturk/imagenet_mturk.json", "79807852426782eb04ae9fcc38454a53eb744bba8ac3213a4d290cfa973995f2"),
    "imagenet/real.json": (f"{REAL}/real.json", "d83e9bff374c631aae8439eb064c7019acc56e1b3bc3f56b8380c2a710b0220b"),
    "imagenet/raters.npz": (f"{REAL}/raters.npz", "d3ffe8082e4e61e9716cbc93a7a4e877e3b1d1240032a176e797b43f19107ec8"),
}
PYX = ("efa71efb00acb0674fcaa20c8efe59c9c5edf8de76cb3df92ea4ba71f01bb94c", "33fcc4c180eb7cf9dbd1ca611bd0494c404677335813e9c4b908ba5318e5a5c7",
       "1b392545232caf7864604c4ba86d2237ddf418a7dffc34ef15322c4fbc858c16", "3a88804c2fe49e4d0ef98525841009ca6d20856c5d02dca553a871f2b7094d33")
for k, digest in enumerate(PYX, 1):
    PUBLIC[f"imagenet/imagenet_val_set_pyx.part{k}_of_4.npy"] = (
        f"https://github.com/cleanlab/label-errors/raw/main/cross_validated_predicted_probabilities/imagenet_val_set_pyx.part{k}_of_4.npy", digest)
REIMAGENET = {"class_update_config.json": "eba57cc4ef6fbe5cb24262605db962b7206d3ca67b7796c63c516193877f5720",
              "reannotation.jsonl": "e25897e79ce5bf0e47a1593e702b75cba70b8409861f93e94af6f47f7d7f91ea"}
WIKI = {  # Wikipedia Talk Labels: Personal Attacks (Wulczyn, Thain and Dixon, 2017), Figshare 4054689
    "wiki_attacks/attack_annotated_comments.tsv": ("https://ndownloader.figshare.com/files/7554634",
                                                   "35348ef473842424f78bee54e83125064eddfbc250ebe49b4258a462a2509126"),
    "wiki_attacks/attack_annotations.tsv": ("https://ndownloader.figshare.com/files/7554637",
                                            "eb97decf252083d359273fe358d7b212614ead2119310c10601fd575fb91b5cf"),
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
    parser.add_argument("what", nargs="+", choices=["test_sets", "pilot_posteriors", "embeddings", "public_test_sets", "reversal_zone",
                                                    "binary_test_sets", "wiki_embeddings", "independent_models", "pilot_positives", "raw", "raw_public", "raw_wiki",
                                                    "reimagenet"])
    args = parser.parse_args()
    for name in args.what:
        if name in ("raw_public", "raw_wiki"):
            for target, (url, digest) in (PUBLIC if name == "raw_public" else WIKI).items():
                download(url, DATA / "raw" / target, digest)
            continue
        if name == "reimagenet":
            from huggingface_hub import hf_hub_download
            for filename, digest in REIMAGENET.items():
                path = Path(hf_hub_download("vrg-prague/ReImageNet", filename, repo_type="dataset", revision="b276020",
                                            local_dir=DATA / "raw" / "imagenet"))
                if sha256(path) != digest:
                    raise SystemExit(f"checksum mismatch for {path}")
            continue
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
