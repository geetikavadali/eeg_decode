"""Extract and cache L2-normalised CLIP image embeddings for THINGS-EEG2 images.

Order matters: images are sorted by (concept folder, filename) which matches the
THINGS-EEG2 trial ordering. Embeddings are saved in that order.

Usage:
  python src/embed_images.py --image_root data/images --out data/clip_embeddings \
      --model ViT-B-32 --pretrained openai

CPU note: ViT-B-32 (512-d) takes roughly 10-30 min for ~16.7k images on a laptop CPU, ViT-L-14
(768-d) can take hours. Alternatively run this one script on a free Colab/Kaggle GPU and copy the
four small .npy outputs back.
"""
import argparse
import os

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm


def list_images(folder):
    paths = []
    for concept in sorted(os.listdir(folder)):
        cdir = os.path.join(folder, concept)
        if not os.path.isdir(cdir):
            continue
        for fn in sorted(os.listdir(cdir)):
            if fn.lower().endswith((".jpg", ".jpeg", ".png")):
                paths.append(os.path.join(cdir, fn))
    return paths


@torch.no_grad()
def embed(paths, model, preprocess, device, batch_size=64):
    out = []
    for i in tqdm(range(0, len(paths), batch_size), desc="embedding"):
        batch = torch.stack(
            [preprocess(Image.open(p).convert("RGB")) for p in paths[i:i + batch_size]]
        ).to(device)
        feats = model.encode_image(batch).float()
        feats = feats / feats.norm(dim=-1, keepdim=True)
        out.append(feats.cpu().numpy())
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image_root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="ViT-B-32")
    ap.add_argument("--pretrained", default="openai")
    ap.add_argument("--batch_size", type=int, default=64)
    args = ap.parse_args()

    import open_clip

    device = ("cuda" if torch.cuda.is_available()
              else "mps" if torch.backends.mps.is_available() else "cpu")
    model, _, preprocess = open_clip.create_model_and_transforms(
        args.model, pretrained=args.pretrained
    )
    model = model.to(device).eval()

    os.makedirs(args.out, exist_ok=True)
    for split in ["training_images", "test_images"]:
        paths = list_images(os.path.join(args.image_root, split))
        print(f"{split}: {len(paths)} images")
        feats = embed(paths, model, preprocess, device, args.batch_size)
        concepts = np.array([os.path.basename(os.path.dirname(p)) for p in paths])
        tag = "train" if split.startswith("train") else "test"
        np.save(os.path.join(args.out, f"{tag}_emb.npy"), feats)
        np.save(os.path.join(args.out, f"{tag}_concepts.npy"), concepts)
        print(f"saved {tag}_emb.npy {feats.shape}")


if __name__ == "__main__":
    main()
