"""Download the 13 MOSAIC datasets into data/raw/ext/<name>/.

Each dataset writes data/raw/ext/<name>/.done on success and is skipped on a later run. The
script exits with status 1 if a dataset could not be fetched. The Hub downloads need
`huggingface_hub` (the `download` extra); the other downloads use curl, and the archives are
unpacked with tar and unzip.

Sources. COCO, iNaturalist 2021 and MASSIVE come from their official distributions. Nine
datasets come from the Hugging Face Hub: four from the dataset owners' repositories
(civil_comments, Amazon-Reviews-2023, go_emotions, clinc_oos) and five from public
third-party mirrors (Places365, UrbanSound8K, CREMA-D, MSR-VTT, Kinetics-400). Every Hub
fetch is pinned to the commit from which the data used here was downloaded (REVISIONS).
Speech Commands comes from the release of this repository (RELEASE), because the Hub's
parquet conversion of google/speech_commands, the source of the copy used here, no longer
exists. The three small label files that normalization also reads (the CLINC150 domain map
and the Places365 category and indoor/outdoor lists) come from the owners' GitHub
repositories at pinned commits and are checked by SHA-256 (LABEL_FILES).

Usage:
    python -m mosaic.data.download [names...]   # default: all datasets
"""

import hashlib
import subprocess
import sys
from pathlib import Path

RAW = Path(__file__).resolve().parents[2] / "data" / "raw" / "ext"
RELEASE = "https://github.com/wshi83/mosaic-benchmark/releases/download/v1.0-pvldb"


def run(args):
    """Print a command and run it; a non-zero exit status raises CalledProcessError."""
    print(f"[run] {' '.join(str(a) for a in args)}", flush=True)
    subprocess.run([str(a) for a in args], check=True)


def fetch(url, out):
    """Download `url` to `out` with curl (up to five retries) unless `out` exists."""
    if not Path(out).exists():
        run(["curl", "-fsL", "--retry", "5", "-C", "-", "-o", out, url])


def hf_files(repo, files, dest, repo_type="dataset"):
    """Download the listed files of a Hub repository into `dest`, at the commit in REVISIONS."""
    from huggingface_hub import hf_hub_download

    for f in files:
        hf_hub_download(
            repo_id=repo, filename=f, repo_type=repo_type, revision=REVISIONS[repo], local_dir=dest
        )


def hf_snapshot(repo, dest, patterns=None):
    """Download a Hub dataset repository into `dest`, at the commit in REVISIONS.

    Args:
        repo: Repository id, a key of REVISIONS.
        dest: Destination directory.
        patterns: Glob patterns of the files to fetch; None fetches all files.
    """
    from huggingface_hub import snapshot_download

    snapshot_download(
        repo_id=repo,
        repo_type="dataset",
        revision=REVISIONS[repo],
        local_dir=dest,
        allow_patterns=patterns,
    )


# Hub commits from which the data was downloaded on 2026-06-12, as recorded by huggingface_hub
# at download time. The speech_commands commit is the Hub's auto-converted parquet branch
# (refs/convert/parquet), which Hugging Face has since removed; it is kept here as the record
# of the source (the dataset sources table, outputs/tables/sources.tex, lists it), and
# speech_commands() fetches the six files from RELEASE instead.
REVISIONS = {
    "google/civil_comments": "f2970eb3a55777454c94069077cc8d9b5866312d",
    "McAuley-Lab/Amazon-Reviews-2023": "2b6d039ed471f2ba5fd2acb718bf33b0a7e5598e",
    "google-research-datasets/go_emotions": "add492243ff905527e67aeb8b80c082af02207c3",
    "clinc/clinc_oos": "155b9c710419136e17307b80d0a13e68cd46b4ec",
    "dpdl-benchmark/Places365-Validation": "f11b9b3c7ddd678ba92fd6862296b0d42c8723bb",
    "google/speech_commands": "88a61cb409d327babe1177480229de411f5d035e",
    "danavery/urbansound8K": "8aa9177a0c5a6949ee4ee4b7fcabb01dfd4ae466",
    "confit/cremad-parquet": "5a54051429170cc5b484cd7f715dfcb5fdf12195",
    "friedrichor/MSR-VTT": "c1af215a96934854f42683c19c51391aaee6f962",
    "kiyoonkim/kinetics-400-targz": "12c9876b9ee78ee75a1bb7229f54b6e5fb1256c8",
}
SPEECH_SHA256 = {  # v0.02 train shards read by normalize (LFS oids of the files used)
    "v0.02/train/0000.parquet": "15565ee70b0d45acdf537413c65f59989513dc0d9eaddf8fb272cc075a58633b",
    "v0.02/train/0001.parquet": "bf8c130fc59cd6704ab25821b6ed5054a558717b3a320551bba43642442875b8",
    "v0.02/train/0002.parquet": "47f30235f8fb8a29a4d9e9521a0022fc4ab853767d37009ecd8159dadf8cd8c6",
    "v0.02/train/0003.parquet": "1666ea3ac135c9083d8109f840c8ec7d7c178f13f8a04a26da0a00374410e231",
    "v0.02/train/0004.parquet": "ef13ef973d7a6bc1700973243abb31ae77f541c002b1b5d6ca7219ee99f7b309",
    "v0.02/train/0005.parquet": "78cdee9e33cf3afcc663f0192856a50c991bf5c059df47c3c15e154cc2709862",
}
# Official MASSIVE 1.1 tarball (the URL that the AmazonScience/massive loader script uses).
MASSIVE_URL = (
    "https://amazon-massive-nlu-dataset.s3.amazonaws.com/amazon-massive-dataset-1.1.tar.gz"
)
MASSIVE_MD5 = "1d84200c8322aa30a2c5d2125869085d"  # 40,251,390 bytes

# Label files that mosaic.data.normalize reads from data/raw/ext/: file name -> (URL at a
# pinned commit of the owners' GitHub repository, SHA-256).
GITHUB = "https://raw.githubusercontent.com"
LABEL_FILES = {
    "clinc_domains.json": (
        f"{GITHUB}/clinc/oos-eval/976178879e5afa9952f60a1f8d3c834f47a25cee/data/domains.json",
        "b947b579d3b8e74b06f93b01083d8efaff2888b43a3e362533bd88a6e1211b3a",
    ),
    "places_categories.txt": (
        f"{GITHUB}/CSAILVision/places365/5260c7f668d6c4d5bb7a0588b90405aed3a8eec1"
        "/categories_places365.txt",
        "2affba635eb657e7ca95f4e6cc69bd9fac29ef4c32aeb83cafdfcd06ec6a1ea6",
    ),
    "places_io.txt": (
        f"{GITHUB}/CSAILVision/places365/8a953ed56438726dc98bdef3796d042e7f1f171e/IO_places365.txt",
        "49f8c7fbeeb70deb055c040a1807a95b234bbac92902e1b6edfffbdd8411e1f1",
    ),
}


def check_digest(path, expected, algo):
    """Raise RuntimeError unless the `algo` hex digest of the file at `path` equals `expected`."""
    h = hashlib.new(algo)
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    if h.hexdigest() != expected:
        raise RuntimeError(f"{path}: {algo} {h.hexdigest()} != pinned {expected}")


def fetch_label_file(name):
    """Download a file of LABEL_FILES into data/raw/ext/ unless it is there; check its SHA-256."""
    url, sha256 = LABEL_FILES[name]
    fetch(url, RAW / name)
    check_digest(RAW / name, sha256, "sha256")


DATASETS = {}


def register(name):
    """Return a decorator that adds a download function to DATASETS under `name`.

    A download function takes the directory of its dataset, data/raw/ext/<name>, and fills it.
    """

    def deco(fn):
        DATASETS[name] = fn
        return fn

    return deco


@register("civil_comments")
def civil_comments(d):
    """Fetch the parquet files of google/civil_comments from the Hub."""
    hf_snapshot("google/civil_comments", d, patterns=["*.parquet"])


@register("amazon_reviews")
def amazon_reviews(d):
    """Fetch the Gift_Cards and All_Beauty reviews of Amazon-Reviews-2023 from the Hub."""
    hf_files(
        "McAuley-Lab/Amazon-Reviews-2023",
        ["raw/review_categories/Gift_Cards.jsonl", "raw/review_categories/All_Beauty.jsonl"],
        d,
    )


@register("go_emotions")
def go_emotions(d):
    """Fetch the simplified/ and raw/ files of GoEmotions from the Hub.

    The simplified/ files hold the aggregated labels; raw/ has one row per rater, for the
    agreement analyses.
    """
    hf_snapshot("google-research-datasets/go_emotions", d, patterns=["simplified/*", "raw/*"])


@register("clinc150")
def clinc150(d):
    """Fetch the `plus` configuration of clinc/clinc_oos from the Hub, and the domain map."""
    hf_snapshot("clinc/clinc_oos", d, patterns=["plus/*"])
    fetch_label_file("clinc_domains.json")


@register("massive")
def massive(d):
    """Fetch the official MASSIVE 1.1 tarball, check its MD5 and extract it."""
    tgz = d / "massive-1.1.tar.gz"
    fetch(MASSIVE_URL, tgz)
    check_digest(tgz, MASSIVE_MD5, "md5")
    run(["tar", "xzf", tgz, "-C", d])  # extracts 1.1/data/en-US.jsonl


@register("coco")
def coco(d):
    """Fetch and unzip the COCO 2017 annotations and the val2017 and train2017 images."""
    for url in (
        "http://images.cocodataset.org/annotations/annotations_trainval2017.zip",
        "http://images.cocodataset.org/zips/val2017.zip",
        "http://images.cocodataset.org/zips/train2017.zip",
    ):
        fetch(url, d / url.split("/")[-1])
    for z in ("annotations_trainval2017.zip", "val2017.zip", "train2017.zip"):
        run(["unzip", "-qn", d / z, "-d", d])


@register("inat2021")
def inat2021(d):
    """Fetch and extract the validation annotations and images of iNaturalist 2021."""
    for url in (
        "https://ml-inat-competition-datasets.s3.amazonaws.com/2021/val.json.tar.gz",
        "https://ml-inat-competition-datasets.s3.amazonaws.com/2021/val.tar.gz",
    ):
        fetch(url, d / url.split("/")[-1])
    run(["tar", "xzf", d / "val.json.tar.gz", "-C", d])
    run(["tar", "xzf", d / "val.tar.gz", "-C", d])


@register("places365")
def places365(d):
    """Fetch the Places365 validation set from a Hub mirror, and the two category lists."""
    hf_snapshot("dpdl-benchmark/Places365-Validation", d, patterns=["*.parquet", "*.txt"])
    fetch_label_file("places_categories.txt")
    fetch_label_file("places_io.txt")


@register("speech_commands")
def speech_commands(d):
    """Fetch the six Speech Commands v0.02 training shards from RELEASE and check each SHA-256.

    A shard that is already in place is not fetched again, but it is still checked.
    """
    # Release asset names: v0.02/train/0000.parquet -> speech_commands-v0.02-train-0000.parquet.
    for f, sha in SPEECH_SHA256.items():
        out = d / f
        if not out.exists():
            out.parent.mkdir(parents=True, exist_ok=True)
            fetch(f"{RELEASE}/speech_commands-{f.replace('/', '-')}", out)
        check_digest(out, sha, "sha256")


@register("urbansound8k")
def urbansound8k(d):
    """Fetch the parquet and CSV files of UrbanSound8K from a Hub mirror."""
    hf_snapshot("danavery/urbansound8K", d, patterns=["*.parquet", "*.csv"])


@register("cremad")
def cremad(d):
    """Fetch the parquet copy of CREMA-D from a Hub mirror."""
    hf_snapshot("confit/cremad-parquet", d)


@register("msrvtt")
def msrvtt(d):
    """Fetch the annotations, category list and video archive of MSR-VTT from a Hub mirror.

    The archive is unzipped into the dataset directory.
    """
    hf_files(
        "friedrichor/MSR-VTT",
        ["raw_data/MSRVTT_data.json", "raw_data/category.txt", "MSRVTT_Videos.zip"],
        d,
    )
    run(["unzip", "-qn", d / "MSRVTT_Videos.zip", "-d", d])


@register("kinetics400")
def kinetics400(d):
    """Fetch the validation archives and annotations of Kinetics-400 from a Hub mirror.

    The 20 archives are extracted into videos/.
    """
    files = [f"val/part_{i}.tar.gz" for i in range(20)] + ["annotations/val.csv"]
    hf_files("kiyoonkim/kinetics-400-targz", files, d)
    vid = d / "videos"
    vid.mkdir(exist_ok=True)
    for i in range(20):
        run(["tar", "xzf", d / "val" / f"part_{i}.tar.gz", "-C", vid])


def main():
    """Download the datasets named on the command line (default: all) and report the failures."""
    names = sys.argv[1:] or list(DATASETS)
    failed = []
    for name in names:
        d = RAW / name
        marker = d / ".done"
        if marker.exists():
            print(f"[skip] {name}", flush=True)
            continue
        d.mkdir(parents=True, exist_ok=True)
        print(f"=== {name} ===", flush=True)
        try:
            DATASETS[name](d)
            marker.touch()
            print(f"[done] {name}", flush=True)
        except Exception as e:
            failed.append(name)
            print(f"[FAIL] {name}: {e}", flush=True)
    print(f"downloads finished (failed: {failed or 'none'})", flush=True)
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
