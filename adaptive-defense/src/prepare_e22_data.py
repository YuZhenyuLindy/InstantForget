"""Prepare E22 cross-domain datasets.

Downloads:
  - ModelNet10/ModelNet40 from the Princeton public ZIP URLs.
  - Brain MRI and COVID-19 Radiography from Kaggle-compatible dataset slugs.

For Kaggle datasets, install either `kagglehub` or the official `kaggle` CLI and
configure credentials on the server. You can override the slugs with:
  BRAIN_MRI_KAGGLE=owner/dataset
  COVID_KAGGLE=owner/dataset
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


MODELNET_URLS = {
    "modelnet10": "https://3dvision.princeton.edu/projects/2014/3DShapeNets/ModelNet10.zip",
    "modelnet40": "https://modelnet.cs.princeton.edu/ModelNet40.zip",
}

DEFAULT_KAGGLE = {
    "brain_mri": "masoudnickparvar/brain-tumor-mri-dataset",
    "covid_radiography": "tawsifurrahman/covid19-radiography-database",
}


def log(msg: str) -> None:
    print(msg, flush=True)


def download_url(url: str, out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists() and out.stat().st_size > 0:
        log(f"[skip] already downloaded {out}")
        return
    log(f"[download] {url}")
    urllib.request.urlretrieve(url, out)


def unzip(zip_path: Path, dst: Path) -> None:
    log(f"[unzip] {zip_path} -> {dst}")
    dst.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(dst)


def find_modelnet_root(dst: Path, dataset: str) -> Path | None:
    wanted = "ModelNet10" if dataset == "modelnet10" else "ModelNet40"
    for p in [dst / wanted, *dst.glob(f"**/{wanted}")]:
        if p.exists() and any((c / "train").exists() for c in p.iterdir() if c.is_dir()):
            return p
    return None


def prepare_modelnet(data_root: Path, dataset: str) -> Path:
    canonical = data_root / ("ModelNet10" if dataset == "modelnet10" else "ModelNet40")
    if find_modelnet_root(data_root, dataset) is not None:
        root = find_modelnet_root(data_root, dataset)
        log(f"[ready] {dataset}: {root}")
        return root

    zip_path = data_root / "_downloads" / f"{canonical.name}.zip"
    download_url(MODELNET_URLS[dataset], zip_path)
    unzip(zip_path, data_root)
    root = find_modelnet_root(data_root, dataset)
    if root is None:
        raise RuntimeError(f"downloaded {dataset}, but could not find extracted ModelNet root under {data_root}")
    if root != canonical and not canonical.exists():
        shutil.move(str(root), str(canonical))
        root = canonical
    log(f"[ready] {dataset}: {root}")
    return root


def run(cmd: list[str], cwd: Path | None = None) -> None:
    log("[cmd] " + " ".join(cmd))
    subprocess.check_call(cmd, cwd=str(cwd) if cwd else None)


def kaggle_download(slug: str, dst: Path) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    marker = dst / ".download_complete"
    if marker.exists() and any(dst.iterdir()):
        log(f"[skip] already downloaded {slug} -> {dst}")
        return

    try:
        import kagglehub  # type: ignore
        path = Path(kagglehub.dataset_download(slug))
        log(f"[kagglehub] {slug} -> {path}")
        for child in path.iterdir():
            target = dst / child.name
            if target.exists():
                continue
            if child.is_dir():
                shutil.copytree(child, target)
            else:
                shutil.copy2(child, target)
        marker.touch()
        return
    except Exception as e:
        log(f"[kagglehub unavailable] {e}")

    if shutil.which("kaggle") is None:
        raise RuntimeError(
            "Kaggle dataset download requires `pip install kagglehub` or the `kaggle` CLI. "
            "Also make sure Kaggle credentials are configured."
        )
    run(["kaggle", "datasets", "download", "-d", slug, "-p", str(dst), "--unzip"])
    marker.touch()


def has_direct_images(path: Path) -> bool:
    return path.exists() and path.is_dir() and any(
        p.is_file() and p.suffix.lower() in IMAGE_EXTS for p in path.iterdir()
    )


def covid_layout_score(path: Path) -> int:
    if not path.exists() or not path.is_dir():
        return 0
    score = 0
    for child in path.iterdir():
        if child.is_dir() and child.name.lower() not in {"images", "masks"} and has_direct_images(child / "images"):
            score += 1
    return score


def find_imagefolder_root(dst: Path, dataset_name: str = "generic") -> Path:
    candidates = []
    for p in [dst, *dst.glob("**/*")]:
        if not p.is_dir():
            continue
        train = p / "train"
        test = p / "test"
        if train.exists() and test.exists() and any(c.is_dir() for c in train.iterdir()):
            return p
        if dataset_name == "covid_radiography":
            score = covid_layout_score(p)
            if score >= 2:
                candidates.append(p)
            continue
        n_class_dirs = sum(1 for c in p.iterdir() if c.is_dir() and not c.name.startswith("."))
        n_files = sum(1 for _ in p.glob("*/*"))
        class_names = {c.name.lower() for c in p.iterdir() if c.is_dir()}
        if n_class_dirs >= 2 and n_files > 20 and not class_names <= {"images", "masks"}:
            candidates.append(p)
    if candidates:
        if dataset_name == "covid_radiography":
            return sorted(candidates, key=lambda x: (-covid_layout_score(x), len(str(x))))[0]
        return sorted(candidates, key=lambda x: len(str(x)))[0]
    raise RuntimeError(f"could not find an ImageFolder-style root under {dst}")


def prepare_kaggle_image_dataset(data_root: Path, name: str, canonical_name: str, slug: str) -> Path:
    canonical = data_root / canonical_name
    if canonical.exists():
        root = find_imagefolder_root(canonical, name)
        log(f"[ready] {name}: {root}")
        return root
    raw = data_root / "_downloads" / name
    kaggle_download(slug, raw)
    root = find_imagefolder_root(raw, name)
    canonical.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(root, canonical)
    log(f"[ready] {name}: {canonical}")
    return canonical


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data_root", default="/scr/user/yuzhenyu/mydir/unlearn/instaForget/data")
    p.add_argument("--datasets", default="modelnet10,brain_mri,covid_radiography")
    p.add_argument("--brain_mri_kaggle", default=os.environ.get("BRAIN_MRI_KAGGLE", DEFAULT_KAGGLE["brain_mri"]))
    p.add_argument("--covid_kaggle", default=os.environ.get("COVID_KAGGLE", DEFAULT_KAGGLE["covid_radiography"]))
    return p.parse_args()


def main() -> int:
    args = parse_args()
    data_root = Path(args.data_root)
    data_root.mkdir(parents=True, exist_ok=True)
    datasets = [x.strip() for x in args.datasets.split(",") if x.strip()]

    roots = {}
    for ds in datasets:
        if ds in MODELNET_URLS:
            roots[ds] = prepare_modelnet(data_root, ds)
        elif ds == "brain_mri":
            roots[ds] = prepare_kaggle_image_dataset(data_root, ds, "BrainMRI", args.brain_mri_kaggle)
        elif ds == "covid_radiography":
            roots[ds] = prepare_kaggle_image_dataset(data_root, ds, "COVID-19_Radiography", args.covid_kaggle)
        else:
            raise ValueError(f"unknown dataset: {ds}")

    log("\n=== E22 data roots ===")
    for k, v in roots.items():
        log(f"{k}={v}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
