"""Embeddings of the image, video and audio datasets, computed locally on a GPU.

- images: CLIP ViT-L-14-quickgelu (as for CLEVR in the UQE validation)
- video: CLIP on the middle frame (as pre-registered; frames via ffmpeg)
- audio: CLAP (laion_clap, music_speech_audioset checkpoint)

Reads the media paths in the `content` column of data/processed/<dataset>.parquet and writes
embeddings/<dataset>/shard_XXXX.npy (SHARD rows each). The job is sharded and resumable like
`mosaic.embed.text`: shards that exist are skipped. It needs the packages of
requirements-media.txt and, for the video datasets, ffmpeg on the PATH.

Usage:
    CUDA_VISIBLE_DEVICES=<card> python -m mosaic.embed.media <dataset> [...]   # e.g. ext/coco
"""

import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from mosaic import config

SHARD = 4096
IMG_BATCH = 128
AUD_BATCH = 64

IMAGE_SETS = {"ext/coco", "ext/places365", "ext/inat2021"}
VIDEO_SETS = {"ext/msrvtt", "ext/kinetics400"}
AUDIO_SETS = {"ext/speech_commands", "ext/urbansound8k", "ext/cremad"}


def middle_frame(path: str, out_png: str) -> bool:
    """Write one frame of the video at `path`, chosen by ffmpeg's thumbnail filter, to `out_png`.

    Returns:
        True if the frame was written; False if ffmpeg failed or ran longer than 60 seconds.
    """
    try:
        subprocess.run(
            [
                "ffmpeg",
                "-loglevel",
                "error",
                "-i",
                path,
                "-vf",
                "thumbnail",
                "-frames:v",
                "1",
                "-y",
                out_png,
            ],
            check=True,
            timeout=60,
            stderr=subprocess.DEVNULL,
        )
        return Path(out_png).exists()
    except Exception:
        return False


def embed_clip(name: str, paths, video: bool = False):
    """Embed images, or one frame of each video, with CLIP and save the shards.

    Shards that exist are skipped. A video that is missing or whose frame cannot be extracted
    is embedded as a blank image.

    Args:
        name: Dataset name; the shards go to `config.EMB_DIR / name`.
        paths: One media path per row.
        video: Whether the paths are videos rather than images.

    Raises:
        RuntimeError: If more than 2% of the files are missing.
    """
    import open_clip
    import torch
    from PIL import Image

    missing = sum(1 for p in paths if not p or not Path(p).exists())
    if missing > 0.02 * len(paths):
        raise RuntimeError(
            f"{name}: {missing}/{len(paths)} files missing; refusing to "
            "embed, since the missing files would get blank vectors"
        )
    if missing:
        print(f"[{name}] WARNING: {missing} missing files will get blank embeddings", flush=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, _, preprocess = open_clip.create_model_and_transforms(
        "ViT-L-14-quickgelu", pretrained="openai", device=device
    )
    model.eval()
    out_dir = config.EMB_DIR / name
    out_dir.mkdir(parents=True, exist_ok=True)
    n_shards = (len(paths) + SHARD - 1) // SHARD
    for si in range(n_shards):
        shard_path = out_dir / f"shard_{si:04d}.npy"
        if shard_path.exists():
            continue
        chunk = paths[si * SHARD : (si + 1) * SHARD]
        vecs = []
        for i in range(0, len(chunk), IMG_BATCH):
            imgs = []
            for p in chunk[i : i + IMG_BATCH]:
                if video:
                    with tempfile.NamedTemporaryFile(suffix=".png") as tf:
                        ok = p and middle_frame(p, tf.name)
                        img = (
                            Image.open(tf.name).convert("RGB")
                            if ok
                            else Image.new("RGB", (224, 224))
                        )
                        imgs.append(preprocess(img))
                else:
                    imgs.append(preprocess(Image.open(p).convert("RGB")))
            batch = torch.stack(imgs).to(device)
            with torch.no_grad():
                v = model.encode_image(batch)
            vecs.append(v.float().cpu().numpy())
        arr = np.concatenate(vecs).astype(np.float32)
        tmp = shard_path.with_suffix(".tmp.npy")
        np.save(tmp, arr)
        tmp.rename(shard_path)
        print(f"[{name}] shard {si + 1}/{n_shards} done", flush=True)


def embed_clap(name: str, paths):
    """Embed audio files with CLAP and save the shards; shards that exist are skipped.

    Args:
        name: Dataset name; the shards go to `config.EMB_DIR / name`.
        paths: One audio path per row.
    """
    import laion_clap
    import torch

    model = laion_clap.CLAP_Module(enable_fusion=False)
    model.load_ckpt()  # default checkpoint
    out_dir = config.EMB_DIR / name
    out_dir.mkdir(parents=True, exist_ok=True)
    n_shards = (len(paths) + SHARD - 1) // SHARD
    for si in range(n_shards):
        shard_path = out_dir / f"shard_{si:04d}.npy"
        if shard_path.exists():
            continue
        chunk = paths[si * SHARD : (si + 1) * SHARD]
        vecs = []
        for i in range(0, len(chunk), AUD_BATCH):
            files = chunk[i : i + AUD_BATCH]
            with torch.no_grad():
                v = model.get_audio_embedding_from_filelist(x=files, use_tensor=False)
            vecs.append(np.asarray(v, dtype=np.float32))
        arr = np.concatenate(vecs)
        tmp = shard_path.with_suffix(".tmp.npy")
        np.save(tmp, arr)
        tmp.rename(shard_path)
        print(f"[{name}] shard {si + 1}/{n_shards} done", flush=True)


def main():
    """Embed each dataset named on the command line with the model of its modality."""
    for name in sys.argv[1:]:
        df = pd.read_parquet(
            config.PROC_DIR / f"{name.removeprefix('ext/')}.parquet"
            if not name.startswith("ext/")
            else config.PROC_DIR / "ext" / f"{name.removeprefix('ext/')}.parquet"
        )
        paths = df["content"].tolist()
        if name in AUDIO_SETS:
            embed_clap(name, paths)
        elif name in VIDEO_SETS:
            embed_clip(name, paths, video=True)
        else:
            embed_clip(name, paths)


if __name__ == "__main__":
    main()
