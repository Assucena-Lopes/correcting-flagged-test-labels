import argparse
import json
import sys
import urllib.request
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from flagged_review.build import EMBEDDINGS, RAW, load_goemotions, load_mhs

TEXT_MODEL = "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"
CLIP_B32 = "laion/CLIP-ViT-B-32-laion2B-s34B-b79K"
CLIP_L14 = "openai/clip-vit-large-patch14"
CLIP_MEAN, CLIP_STD = [0.48145466, 0.4578275, 0.40821073], [0.26862954, 0.26130258, 0.27577711]


def texts(name, limit):
    t = load_goemotions(5 if name.endswith("min5") else 4)[2] if name.startswith("goemotions") else load_mhs()[2]
    t = t.iloc[:limit] if limit else t
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(TEXT_MODEL, device="cpu")
    x = model.encode(list(t.values), batch_size=64, show_progress_bar=False, normalize_embeddings=True)
    return x, [str(i) for i in t.index]


def coco_images(limit):
    from flagged_review.build import load_coco
    ids = load_coco()[0]
    ids = ids[:limit] if limit else ids
    meta = {im["id"]: im for im in json.load(open(RAW / "coco" / "annotations" / "instances_train2017.json"))["images"]}
    folder = RAW / "coco" / "images"
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for i in ids:
        p = folder / meta[i]["file_name"]
        if not p.exists():
            urllib.request.urlretrieve(meta[i]["coco_url"], p)
        paths.append(p)
    return ids, paths


def clip_b32(paths):
    import torch
    from PIL import Image
    from transformers import CLIPImageProcessor, CLIPModel
    model, processor = CLIPModel.from_pretrained(CLIP_B32).eval(), CLIPImageProcessor.from_pretrained(CLIP_B32)
    out = []
    with torch.no_grad():
        for i in range(0, len(paths), 128):
            images = [Image.open(p).convert("RGB") for p in paths[i:i + 128]]
            e = model.get_image_features(pixel_values=processor(images=images, return_tensors="pt")["pixel_values"])
            e = getattr(e, "pooler_output", e)
            out.append(torch.nn.functional.normalize(e, dim=-1).numpy())
    return np.vstack(out).astype(np.float32)


def clip_l14(paths):
    import torch
    from PIL import Image
    from transformers import CLIPVisionModelWithProjection
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = CLIPVisionModelWithProjection.from_pretrained(CLIP_L14).eval().to(device)
    mean = torch.tensor(CLIP_MEAN).view(1, 3, 1, 1).to(device)
    std = torch.tensor(CLIP_STD).view(1, 3, 1, 1).to(device)
    pixels = np.zeros((len(paths), 3, 224, 224), np.uint8)
    for k, p in enumerate(paths):
        im = Image.open(p).convert("RGB")
        w, h = im.size
        s = 224 / min(w, h)
        im = im.resize((max(224, round(w * s)), max(224, round(h * s))), Image.BICUBIC)
        w, h = im.size
        left, top = (w - 224) // 2, (h - 224) // 2
        pixels[k] = np.asarray(im.crop((left, top, left + 224, top + 224))).transpose(2, 0, 1)
    out = []
    with torch.no_grad():
        for i in range(0, len(pixels), 64):
            x = (torch.as_tensor(pixels[i:i + 64]).to(device).float() / 255 - mean) / std
            out.append(torch.nn.functional.normalize(model(pixel_values=x).image_embeds, dim=-1).cpu().numpy())
    return np.vstack(out).astype(np.float32)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--which", nargs="+", default=["goemotions_mpnet", "goemotions_mpnet_min5", "mhs_mpnet", "coco_clip_b32", "coco_clip_l14"])
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--output", default=str(EMBEDDINGS))
    args = parser.parse_args()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    for name in args.which:
        if "mpnet" in name:
            x, ids = texts(name, args.limit)
        else:
            image_ids, paths = coco_images(args.limit)
            x, ids = (clip_b32 if name == "coco_clip_b32" else clip_l14)(paths), [str(i) for i in image_ids]
        np.savez_compressed(out / f"{name}.npz", X=x, ids=np.array(ids))
        reference = EMBEDDINGS / f"{name}.npz"
        if reference.exists() and out != EMBEDDINGS:
            r = np.load(reference)
            assert list(r["ids"][:len(ids)]) == ids
            cos = (x * r["X"][:len(ids)]).sum(1)
            print(f"{name}: {len(ids)} items, max |difference| {np.abs(x - r['X'][:len(ids)]).max():.2e}, minimum cosine {cos.min():.6f}", flush=True)


if __name__ == "__main__":
    main()
