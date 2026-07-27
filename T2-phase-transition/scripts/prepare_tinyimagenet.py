"""Download and reorganize Tiny-ImageNet-200 into an ImageFolder layout.

Tiny-ImageNet ships in a layout that torchvision.ImageFolder cannot use directly
for the validation split:

  tiny-imagenet-200/
    train/<wnid>/images/*.JPEG            # class = <wnid>, but nested under images/
    val/images/*.JPEG                     # ALL classes flat in one dir
    val/val_annotations.txt               # filename \t wnid \t bbox...
    wnids.txt, words.txt

This script produces a clean two-level layout that the scale-up runner
(run_e28_scale.py, via collect_imagefolder_samples) consumes without special
casing:

  <out_root>/train/<wnid>/*.JPEG
  <out_root>/test/<wnid>/*.JPEG          # rebuilt from val_annotations.txt

By default it hardlinks (falls back to copy across filesystems) so no extra disk
is used when out_root is on the same volume as the extracted archive.

Usage:
    # download + prepare into ./data/tiny-imagenet-200-if
    python scripts/prepare_tinyimagenet.py --out_root data/tiny-imagenet-200-if

    # if you already extracted the zip somewhere:
    python scripts/prepare_tinyimagenet.py \
        --src /path/to/tiny-imagenet-200 --out_root data/tiny-imagenet-200-if
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

URL = "http://cs231n.stanford.edu/tiny-imagenet-200.zip"


def download(dest_zip: Path) -> None:
    if dest_zip.exists():
        print(f"[skip] archive already present: {dest_zip}")
        return
    dest_zip.parent.mkdir(parents=True, exist_ok=True)
    print(f"[download] {URL} -> {dest_zip}")

    def _hook(blocks, block_size, total):
        if total > 0:
            pct = min(100, 100 * blocks * block_size / total)
            sys.stdout.write(f"\r  {pct:5.1f}%")
            sys.stdout.flush()

    urllib.request.urlretrieve(URL, dest_zip, _hook)
    sys.stdout.write("\n")


def extract(dest_zip: Path, extract_to: Path) -> Path:
    src = extract_to / "tiny-imagenet-200"
    if src.exists():
        print(f"[skip] already extracted: {src}")
        return src
    print(f"[extract] {dest_zip} -> {extract_to}")
    with zipfile.ZipFile(dest_zip) as zf:
        zf.extractall(extract_to)
    return src


def _link_or_copy(src: Path, dst: Path) -> None:
    if dst.exists():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def build_train(src: Path, out_root: Path) -> int:
    """Flatten train/<wnid>/images/*.JPEG -> out/train/<wnid>/*.JPEG."""
    n = 0
    train_src = src / "train"
    for wnid_dir in sorted(p for p in train_src.iterdir() if p.is_dir()):
        img_dir = wnid_dir / "images"
        srcs = img_dir if img_dir.is_dir() else wnid_dir
        for img in sorted(srcs.glob("*.JPEG")):
            _link_or_copy(img, out_root / "train" / wnid_dir.name / img.name)
            n += 1
    return n


def build_test(src: Path, out_root: Path) -> int:
    """Rebuild val/ into out/test/<wnid>/*.JPEG using val_annotations.txt."""
    ann = src / "val" / "val_annotations.txt"
    val_images = src / "val" / "images"
    if not ann.exists():
        raise FileNotFoundError(f"missing {ann}; is this a real Tiny-ImageNet extraction?")
    n = 0
    with open(ann) as f:
        for line in f:
            parts = line.split("\t")
            if len(parts) < 2:
                continue
            fname, wnid = parts[0], parts[1]
            src_img = val_images / fname
            if src_img.exists():
                _link_or_copy(src_img, out_root / "test" / wnid / fname)
                n += 1
    return n


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_root", required=True, help="destination ImageFolder root")
    ap.add_argument("--src", default=None, help="path to an already-extracted tiny-imagenet-200 dir")
    ap.add_argument("--cache_dir", default="data/_tinyimagenet_cache", help="where to download/extract")
    args = ap.parse_args()

    out_root = Path(args.out_root)
    if (out_root / "train").exists() and (out_root / "test").exists():
        n_tr = sum(1 for _ in (out_root / "train").rglob("*.JPEG"))
        n_te = sum(1 for _ in (out_root / "test").rglob("*.JPEG"))
        print(f"[done] layout already present at {out_root} (train={n_tr}, test={n_te})")
        return 0

    if args.src:
        src = Path(args.src).expanduser()
        if not src.exists():
            raise FileNotFoundError(src)
    else:
        cache = Path(args.cache_dir)
        dest_zip = cache / "tiny-imagenet-200.zip"
        download(dest_zip)
        src = extract(dest_zip, cache)

    print(f"[build] train from {src}")
    n_tr = build_train(src, out_root)
    print(f"[build] test from {src}")
    n_te = build_test(src, out_root)

    n_classes = len([p for p in (out_root / "train").iterdir() if p.is_dir()])
    print(f"[done] {out_root}: {n_classes} classes, train={n_tr}, test={n_te}")
    print("Pass this path as --data_root to run_e28_scale.py.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
