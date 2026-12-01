"""Normalize the four UQE datasets into data/processed/<name>.parquet.

The datasets are those that UQE (Dai et al., 2024) was evaluated on: IMDB, ABCD, AirDialog
and CLEVR. Reads the raw files under data/raw/ (aclImdb/, abcd_v1.1.json, the train and
validation files airdialogue_*.parquet, and CLEVR_v1.0/) and writes imdb.parquet,
abcd.parquet, airdialog.parquet and clevr.parquet. A dataset whose output exists is
skipped, and the row count of each is checked against EXPECTED.

Schema: row_id (int), content (text, or the path of an image), label (a string or JSON).

Usage:
    python -m experiments.uqe_validation.normalize_data
"""

import json

import pandas as pd

from mosaic.config import PROC_DIR, RAW_DIR


def normalize_imdb() -> pd.DataFrame:
    rows = []
    for split in ("train", "test"):
        for lab in ("pos", "neg"):
            for p in sorted((RAW_DIR / "aclImdb" / split / lab).glob("*.txt")):
                rows.append((p.read_text(encoding="utf-8").replace("<br />", "\n"), lab))
    return pd.DataFrame(
        {"row_id": range(len(rows)), "content": [r[0] for r in rows], "label": [r[1] for r in rows]}
    )


def normalize_abcd() -> pd.DataFrame:
    data = json.load(open(RAW_DIR / "abcd_v1.1.json"))
    rows = []
    for split in ("train", "dev", "test"):
        for convo in data[split]:
            text = "\n".join(f"[{speaker}]: {utt}" for speaker, utt in convo["original"])
            rows.append((text, convo["scenario"]["flow"]))
    return pd.DataFrame(
        {"row_id": range(len(rows)), "content": [r[0] for r in rows], "label": [r[1] for r in rows]}
    )


def normalize_airdialog() -> pd.DataFrame:
    parts = []
    for f in (
        "airdialogue_train-00000-of-00001.parquet",
        "airdialogue_validation-00000-of-00001.parquet",
    ):
        df = pd.read_parquet(RAW_DIR / f, columns=["action", "dialogue"])
        parts.append(
            pd.DataFrame(
                {
                    "content": ["\n".join(d) for d in df["dialogue"]],
                    "label": [a["status"] for a in df["action"]],
                }
            )
        )
    out = pd.concat(parts, ignore_index=True)
    out.insert(0, "row_id", range(len(out)))
    return out


def normalize_clevr() -> pd.DataFrame:
    scenes = json.load(open(RAW_DIR / "CLEVR_v1.0/scenes/CLEVR_val_scenes.json"))["scenes"]
    rows = []
    for s in sorted(scenes, key=lambda x: x["image_index"]):
        label = {
            "obj_count": len(s["objects"]),
            "n_spheres": sum(1 for o in s["objects"] if o["shape"] == "sphere"),
        }
        rows.append(
            (str(RAW_DIR / "CLEVR_v1.0/images/val" / s["image_filename"]), json.dumps(label))
        )
    return pd.DataFrame(
        {"row_id": range(len(rows)), "content": [r[0] for r in rows], "label": [r[1] for r in rows]}
    )


EXPECTED = {"imdb": 50_000, "abcd": 10_042, "airdialog": 361_822, "clevr": 15_000}


def main():
    PROC_DIR.mkdir(parents=True, exist_ok=True)
    for name, fn in [
        ("imdb", normalize_imdb),
        ("abcd", normalize_abcd),
        ("airdialog", normalize_airdialog),
        ("clevr", normalize_clevr),
    ]:
        out = PROC_DIR / f"{name}.parquet"
        if out.exists():
            print(f"[skip] {name}")
            continue
        df = fn()
        assert len(df) == EXPECTED[name], f"{name}: {len(df)} != {EXPECTED[name]}"
        df.to_parquet(out, index=False)
        print(f"[done] {name}: {len(df)} rows -> {out}")


if __name__ == "__main__":
    main()
