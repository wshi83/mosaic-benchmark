"""CLIP ViT-L/14 embeddings of the CLEVR validation images.

UQE (Dai et al., 2024) used Google Vertex multimodal embeddings of dimension 512. Reads the
image paths from data/processed/clevr.parquet and writes embeddings/clevr/shard_*.npy,
4096 images per shard; a shard that exists is skipped. Falls back to the CPU if CUDA is
unavailable.

Usage:
    CUDA_VISIBLE_DEVICES=<card> python -m experiments.uqe_validation.embed_clevr
"""

import numpy as np
import pandas as pd
import torch
from PIL import Image

from mosaic import config

BATCH = 64


def main():
    import open_clip

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, _, preprocess = open_clip.create_model_and_transforms(
        "ViT-L-14-quickgelu", pretrained="openai", device=device
    )
    model.eval()

    df = pd.read_parquet(config.PROC_DIR / "clevr.parquet", columns=["content"])
    paths = df["content"].tolist()
    out_dir = config.EMB_DIR / "clevr"
    out_dir.mkdir(parents=True, exist_ok=True)

    SHARD = 4096
    n_shards = (len(paths) + SHARD - 1) // SHARD
    for si in range(n_shards):
        shard_path = out_dir / f"shard_{si:04d}.npy"
        if shard_path.exists():
            continue
        chunk = paths[si * SHARD : (si + 1) * SHARD]
        vecs = []
        for i in range(0, len(chunk), BATCH):
            imgs = torch.stack(
                [preprocess(Image.open(p).convert("RGB")) for p in chunk[i : i + BATCH]]
            ).to(device)
            with torch.no_grad():
                v = model.encode_image(imgs)
            vecs.append(v.float().cpu().numpy())
        arr = np.concatenate(vecs).astype(np.float32)
        tmp = shard_path.with_suffix(".tmp.npy")
        np.save(tmp, arr)
        tmp.rename(shard_path)
        print(f"[clevr] shard {si + 1}/{n_shards} done", flush=True)


if __name__ == "__main__":
    main()
