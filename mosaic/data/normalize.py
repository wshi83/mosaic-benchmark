"""Normalize the 13 MOSAIC datasets to data/processed/ext/<name>.parquet.

Reads the downloads in data/raw/ext/<name>/ and writes one parquet file per dataset with
the columns row_id, content and label. `label` is a JSON string for rich label sets;
`content` is text, or the path of a media file for image, audio and video rows. Images and
audio clips that the downloads hold inside parquet files are written to
data/processed/ext/<name>_img/ and data/processed/ext/<name>_audio/. A dataset is skipped
when its parquet file exists or its download has not finished. CLINC150 also reads
data/raw/ext/clinc_domains.json, and Places365 reads data/raw/ext/places_categories.txt and
data/raw/ext/places_io.txt; the download script fetches all three.

Normalization fails (and writes no parquet file) when a dataset's row count differs from
EXPECTED or when any committed pool in results/oracle_sweep/ disagrees with it: the pools
store row indices, so every pooled row must exist and its gold label, recomputed from the
new label column, must equal the gold label recorded in the sweep. A re-sharded or
re-ordered upstream revision is caught here instead of silently misaligning the pools.

Usage:
    python -m mosaic.data.normalize [names...]
    python -m mosaic.data.normalize --verify [names...]   # re-check existing parquet files
"""

import json
import sys
from pathlib import Path

import pandas as pd

from mosaic.config import PROC_DIR, RAW_DIR, ROOT

EXT_RAW = RAW_DIR / "ext"
EXT_PROC = PROC_DIR / "ext"

NORMALIZERS, EXPECTED = {}, {}


def register(name, expected_rows):
    """Return a decorator that registers a normalizer and its expected row count under `name`.

    A normalizer takes no argument and returns the (row_id, content, label) frame of its
    dataset.
    """

    def deco(fn):
        NORMALIZERS[name] = fn
        EXPECTED[name] = expected_rows
        return fn

    return deco


def _df(content, labels):
    """Build the (row_id, content, label) frame; labels that are not strings become JSON."""
    return pd.DataFrame(
        {
            "row_id": range(len(content)),
            "content": content,
            "label": [json.dumps(l) if not isinstance(l, str) else l for l in labels],
        }
    )


@register("civil_comments", 1_804_874)
def civil_comments():
    """Return the Civil Comments training rows, labeled with the seven toxicity scores."""
    files = sorted((EXT_RAW / "civil_comments").rglob("*train*.parquet"))
    parts = [pd.read_parquet(f) for f in files]
    df = pd.concat(parts, ignore_index=True)
    cols = [
        "toxicity",
        "severe_toxicity",
        "obscene",
        "threat",
        "insult",
        "identity_attack",
        "sexual_explicit",
    ]
    labels = df[cols].to_dict("records")
    return _df(df["text"].tolist(), labels)


@register("amazon_reviews", 853_938)
def amazon_reviews():
    """Return the Gift_Cards and All_Beauty reviews of Amazon Reviews 2023.

    The content is the title and the text of a review; the label holds the rating, the
    category and the verified-purchase flag.
    """
    rows, labels = [], []
    for cat in ("Gift_Cards", "All_Beauty"):
        f = EXT_RAW / "amazon_reviews" / "raw" / "review_categories" / f"{cat}.jsonl"
        for line in open(f):
            r = json.loads(line)
            rows.append((r.get("title") or "") + "\n" + (r.get("text") or ""))
            labels.append(
                {
                    "rating": r["rating"],
                    "category": cat,
                    "verified_purchase": bool(r.get("verified_purchase")),
                }
            )
    return _df(rows, labels)


@register("go_emotions", 43_410)
def go_emotions():
    """Return the GoEmotions training rows (simplified labels), labeled with emotion names."""
    files = sorted((EXT_RAW / "go_emotions" / "simplified").glob("*train*.parquet"))
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    names = [
        "admiration",
        "amusement",
        "anger",
        "annoyance",
        "approval",
        "caring",
        "confusion",
        "curiosity",
        "desire",
        "disappointment",
        "disapproval",
        "disgust",
        "embarrassment",
        "excitement",
        "fear",
        "gratitude",
        "grief",
        "joy",
        "love",
        "nervousness",
        "optimism",
        "pride",
        "realization",
        "relief",
        "remorse",
        "sadness",
        "surprise",
        "neutral",
    ]
    labels = [{"emotions": [names[i] for i in row]} for row in df["labels"]]
    return _df(df["text"].tolist(), labels)


@register("clinc150", 15_250)
def clinc150():
    """Return the CLINC150 training rows, labeled with the intent and its domain.

    The domain of an intent comes from data/raw/ext/clinc_domains.json; out-of-scope rows
    get the domain "oos".
    """
    files = sorted((EXT_RAW / "clinc150").rglob("*train*.parquet"))
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    domains = json.load(open(EXT_RAW / "clinc_domains.json"))
    # In the Hub's 'plus' configuration the intent is a ClassLabel integer; the names are
    # recovered from the parquet metadata.
    import pyarrow.parquet as pq

    meta = pq.read_schema(files[0]).metadata or {}
    intent_names = None
    for k, v in meta.items():
        if b"huggingface" in k:
            info = json.loads(v)
            feats = info.get("info", {}).get("features", {})
            intent_names = feats.get("intent", {}).get("names")
    assert intent_names, "ClassLabel names missing from parquet metadata"
    i2d = {i: d for d, intents in domains.items() for i in intents}
    i2d["oos"] = "oos"
    labels = [
        {"intent": intent_names[i], "domain": i2d.get(intent_names[i], "oos")} for i in df["intent"]
    ]
    return _df(df["text"].tolist(), labels)


@register("massive", 11_514)
def massive():
    """Return the en-US training utterances of MASSIVE, labeled with intent and scenario."""
    f = EXT_RAW / "massive" / "1.1" / "data" / "en-US.jsonl"
    rows, labels = [], []
    for line in open(f):
        r = json.loads(line)
        if r["partition"] == "train":
            rows.append(r["utt"])
            labels.append({"intent": r["intent"], "scenario": r["scenario"]})
    return _df(rows, labels)


@register("coco", 5_000)
def coco():
    """Return the COCO val2017 images, labeled from the instance annotations.

    The label holds the number of objects per category, their total and the supercategories
    that are present.
    """
    d = EXT_RAW / "coco"
    ann = json.load(open(d / "annotations" / "instances_val2017.json"))
    cats = {c["id"]: c for c in ann["categories"]}
    per_img = {}
    for a in ann["annotations"]:
        e = per_img.setdefault(a["image_id"], {})
        name = cats[a["category_id"]]["name"]
        e[name] = e.get(name, 0) + 1
    rows, labels = [], []
    for img in ann["images"]:
        counts = per_img.get(img["id"], {})
        supers = sorted(
            {
                cats[c["id"]]["supercategory"]
                for c in ann["categories"]
                if cats[c["id"]]["name"] in counts
            }
        )
        rows.append(str(d / "val2017" / img["file_name"]))
        labels.append(
            {"counts": counts, "n_objects": sum(counts.values()), "supercategories": supers}
        )
    return _df(rows, labels)


@register("inat2021", 100_000)
def inat2021():
    """Return the iNaturalist 2021 validation images, labeled with the taxonomy of the species."""
    d = EXT_RAW / "inat2021"
    ann = json.load(open(d / "val.json"))
    cats = {c["id"]: c for c in ann["categories"]}
    img_by_id = {i["id"]: i for i in ann["images"]}
    rows, labels = [], []
    for a in ann["annotations"]:
        c = cats[a["category_id"]]
        img = img_by_id[a["image_id"]]
        rows.append(str(d / img["file_name"]))
        labels.append(
            {
                k: c.get(k)
                for k in (
                    "kingdom",
                    "phylum",
                    "class",
                    "order",
                    "family",
                    "genus",
                    "common_name",
                    "name",
                )
            }
        )
    return _df(rows, labels)


@register("places365", 36_500)
def places365():
    """Return the Places365 validation images, labeled with scene and indoor/outdoor.

    The images are written to data/processed/ext/places365_img/.
    """
    d = EXT_RAW / "places365"
    files = sorted(f for f in d.rglob("*.parquet") if f.name.startswith("val-"))
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    img_dir = EXT_PROC / "places365_img"
    img_dir.mkdir(parents=True, exist_ok=True)
    rows, labels = [], []
    img_col = "image" if "image" in df.columns else df.columns[0]
    lab_col = "label" if "label" in df.columns else df.columns[1]
    for i, (img, lab) in enumerate(zip(df[img_col], df[lab_col])):
        p = img_dir / f"{i:06d}.jpg"
        if not p.exists():
            p.write_bytes(img["bytes"])
        rows.append(str(p))
        labels.append({"scene_idx": int(lab)})
    # Official CSAIL mappings (the index order is that of the standard categories file).
    cats, io = {}, {}
    for line in open(EXT_RAW / "places_categories.txt"):
        path, idx = line.rsplit(" ", 1)
        cats[int(idx)] = path.strip().split("/", 2)[2].replace("/", " - ").replace("_", " ")
    for j, line in enumerate(open(EXT_RAW / "places_io.txt")):
        io[j] = "indoor" if line.rsplit(" ", 1)[1].strip() == "1" else "outdoor"
    labels = [{"scene": cats[l["scene_idx"]], "in_out": io[l["scene_idx"]]} for l in labels]
    return _df(rows, labels)


def _audio_from_parquet(src_dir, out_name, label_fn, audio_col="audio"):
    """Write the audio clip of every parquet row to data/processed/ext/<out_name>/.

    `label_fn` takes a row and its parquet file and returns the label of the row. Returns the
    (row_id, content, label) frame, with the clip paths as content.
    """
    files = sorted(Path(src_dir).rglob("*.parquet"))
    out_dir = EXT_PROC / out_name
    out_dir.mkdir(parents=True, exist_ok=True)
    rows, labels = [], []
    i = 0
    for f in files:
        df = pd.read_parquet(f)
        for _, r in df.iterrows():
            p = out_dir / f"{i:06d}.wav"
            if not p.exists():
                p.write_bytes(r[audio_col]["bytes"])
            rows.append(str(p))
            labels.append(label_fn(r, f))
            i += 1
    return _df(rows, labels)


@register("speech_commands", 84_848)
def speech_commands():
    """Return the Speech Commands v0.02 training clips, labeled with the spoken word.

    The clips are written to data/processed/ext/speech_commands_audio/.
    """
    files = sorted(
        f for f in (EXT_RAW / "speech_commands").rglob("*.parquet") if f.parent.name == "train"
    )
    import pyarrow.parquet as pq

    meta = pq.read_schema(files[0]).metadata or {}
    names = None
    for k, v in meta.items():
        if b"huggingface" in k:
            names = json.loads(v).get("info", {}).get("features", {}).get("label", {}).get("names")
    out_dir = EXT_PROC / "speech_commands_audio"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows, labels = [], []
    i = 0
    for f in files:
        df = pd.read_parquet(f)
        for _, r in df.iterrows():
            p = out_dir / f"{i:06d}.wav"
            if not p.exists():
                p.write_bytes(r["audio"]["bytes"])
            rows.append(str(p))
            labels.append({"word": names[r["label"]] if names else str(r["label"])})
            i += 1
    return _df(rows, labels)


@register("urbansound8k", 8_732)
def urbansound8k():
    """Return the UrbanSound8K clips, labeled with the sound class.

    The clips are written to data/processed/ext/urbansound8k_audio/.
    """
    return _audio_from_parquet(
        EXT_RAW / "urbansound8k",
        "urbansound8k_audio",
        lambda r, f: {"class": r.get("class", r.get("classID"))},
    )


@register("cremad", 7_442)
def cremad():
    """Return the CREMA-D clips, labeled with the emotion and the split.

    The clips are written to data/processed/ext/cremad_audio/.
    """
    names = ["anger", "disgust", "fear", "happy", "neutral", "sad"]  # ClassLabel order

    def lab(r, f):
        v = r.get("label", r.get("emotion"))
        return {"emotion": names[int(v)] if str(v).isdigit() else str(v), "split": f.parent.name}

    return _audio_from_parquet(EXT_RAW / "cremad", "cremad_audio", lab)


@register("msrvtt", 10_000)
def msrvtt():
    """Return the MSR-VTT videos in the order of their numeric ids, labeled with the category.

    An assertion fails if a video file is missing.
    """
    d = EXT_RAW / "msrvtt"
    data = json.load(open(d / "raw_data" / "MSRVTT_data.json"))
    cat_names = {}
    for line in open(d / "raw_data" / "category.txt"):
        parts = line.strip().split("\t")
        if len(parts) == 2:
            cat_names[int(parts[1])] = parts[0]
    rows, labels = [], []
    vids = {v["video_id"]: v for v in data["videos"]}
    for vid_id in sorted(vids, key=lambda x: int(x.replace("video", ""))):
        v = vids[vid_id]
        rows.append(str(d / "video" / f"{vid_id}.mp4"))  # zip extracts to video/
        labels.append({"category": cat_names.get(v["category"], str(v["category"]))})
    missing = sum(1 for r in rows if not Path(r).exists())
    assert missing == 0, f"msrvtt: {missing} video files missing"
    return _df(rows, labels)


@register("kinetics400", 19_906)
def kinetics400():
    """Return the Kinetics-400 validation videos listed in val.csv, labeled with the action.

    A video that is not on disk gets an empty path.
    """
    d = EXT_RAW / "kinetics400"
    ann = pd.read_csv(d / "annotations" / "val.csv")
    vid_dir = d / "videos"
    files = {p.stem: p for p in vid_dir.rglob("*.mp4")}
    rows, labels = [], []
    for _, r in ann.iterrows():
        stem = f"{r['youtube_id']}_{r['time_start']:06d}_{r['time_end']:06d}"
        p = files.get(stem)
        rows.append(str(p) if p else "")
        labels.append({"action": r["label"]})
    return _df(rows, labels)


def check_against_pools(name, df):
    """Raise SystemExit if `df` does not reproduce the rows indexed by the committed sweep pools.

    The row count must equal EXPECTED[name]. For every condition on this dataset that has a
    file in results/oracle_sweep/, each pooled row must exist and its gold label, recomputed
    from the label column, must equal the recorded one.
    """
    if len(df) != EXPECTED[name]:
        raise SystemExit(
            f"[FAIL] {name}: {len(df)} rows != expected {EXPECTED[name]} "
            "(upstream revision differs from the one the pools were drawn on)"
        )
    from mosaic.conditions import TEXT_CONDITIONS
    from mosaic.conditions_media import MEDIA_CONDITIONS

    sweep = ROOT / "results" / "oracle_sweep"
    labels = df["label"].tolist()
    n_checked = 0
    for key, c in {**TEXT_CONDITIONS, **MEDIA_CONDITIONS}.items():
        f = sweep / f"{key.replace('/', '_')}.jsonl"
        if c["dataset"] != f"ext/{name}" or not f.exists():
            continue
        for line in open(f):
            r = json.loads(line)
            i = r["row_id"]
            if not 0 <= i < len(df) or int(bool(c["gt"](labels[i]))) != r["gold"]:
                raise SystemExit(
                    f"[FAIL] {name}: pooled row {i} of {key} does not match "
                    f"the committed gold label ({f.relative_to(ROOT)})"
                )
            n_checked += 1
    print(f"[ok] {name}: {len(df)} rows; {n_checked} pooled gold labels match")


def main():
    """Normalize the datasets named on the command line (default: all).

    With --verify as the first argument, the existing parquet files are checked against the
    pools instead and nothing is written.
    """
    args = sys.argv[1:]
    if args[:1] == ["--verify"]:
        for name in args[1:] or list(NORMALIZERS):
            out = EXT_PROC / f"{name}.parquet"
            if out.exists():
                check_against_pools(name, pd.read_parquet(out, columns=["label"]))
            else:
                print(f"[missing] {out}")
        return
    EXT_PROC.mkdir(parents=True, exist_ok=True)
    for name in args or list(NORMALIZERS):
        out = EXT_PROC / f"{name}.parquet"
        if out.exists():
            print(f"[skip] {name}")
            continue
        marker = EXT_RAW / name / ".done"
        if not marker.exists():
            print(f"[wait] {name}: download not finished")
            continue
        df = NORMALIZERS[name]()
        check_against_pools(name, df)
        df.to_parquet(out, index=False)
        print(f"[done] {name}: {len(df)} rows")


if __name__ == "__main__":
    main()
