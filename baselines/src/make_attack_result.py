"""Adapter: package our HookedResNet18 backdoored checkpoint + our poisoned CIFAR-10 test
set into BackdoorBench's `record/<name>/attack_result.pt`, so its defense CLIs (fp/i-bau/
nad/npd) run on OUR checkpoints. Written against the verified BackdoorBench main-branch API.

MUST be run from inside a BackdoorBench checkout (so `utils.*` imports resolve), e.g.:
    cd BackdoorBench
    PYTHONPATH=. python <this>/make_attack_result.py \
        --ckpt /path/T2/results/badnets__0/ckpt.pt \
        --trigger badnets --seed 0 \
        --t2_src /path/to/InstantForget/T2-phase-transition/src \
        --run_name badnets_resnet18_s0

Prereq: apply patch_backdoorbench.py first (CIFAR stem + npd assert).

Our checkpoint is a HookedResNet18 state_dict with keys:
    backbone.0.* (conv1), backbone.1.* (bn1), backbone.4.* (layer1), backbone.5.* (layer2),
    backbone.6.* (layer3), backbone.7.* (layer4), head.* (fc)
We remap to torchvision resnet18 keys: conv1/bn1/layer1../layer4/fc — same param count & order.
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import sys
from collections import OrderedDict
from pathlib import Path
from types import ModuleType

# This script lives outside the BackdoorBench tree but must import its `utils.*`.
# Python auto-prepends THIS script's dir to sys.path, which shadows BackdoorBench's
# `utils`. Force the current working directory (the BackdoorBench root we're run from)
# to the FRONT of sys.path so `import utils.aggregate_block...` resolves correctly.
sys.path.insert(0, os.getcwd())

import numpy as np
import torch
from PIL import Image


# ---- map HookedResNet18 state_dict keys -> torchvision resnet18 keys ----
_PREFIX_MAP = [
    ("backbone.0.", "conv1."),
    ("backbone.1.", "bn1."),
    ("backbone.4.", "layer1."),
    ("backbone.5.", "layer2."),
    ("backbone.6.", "layer3."),
    ("backbone.7.", "layer4."),
    ("head.", "fc."),
]

def remap_state_dict(sd: dict) -> "OrderedDict":
    out = OrderedDict()
    for k, v in sd.items():
        nk = None
        for src, dst in _PREFIX_MAP:
            if k.startswith(src):
                nk = dst + k[len(src):]; break
        if nk is None:
            # backbone.2/3/8 are relu/maxpool/avgpool (no params) — should not appear
            raise KeyError(f"unmapped key {k}")
        out[nk] = v
    return out


def load_t2_module(t2_src: str, name: str):
    src = Path(t2_src)
    pkg = sys.modules.get("tsrc")
    if pkg is None:
        pkg = ModuleType("tsrc"); pkg.__path__ = [str(src)]; sys.modules["tsrc"] = pkg
    spec = importlib.util.spec_from_file_location(f"tsrc.{name}", src / f"{name}.py")
    mod = importlib.util.module_from_spec(spec); sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def pil_to_chw01(img: Image.Image) -> torch.Tensor:
    arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0   # HWC [0,1]
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous()       # CHW

def chw01_to_uint8_hwc(t: torch.Tensor) -> np.ndarray:
    arr = (t.clamp(0, 1).permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
    return arr


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--trigger", required=True, choices=["badnets","blended","wanet","sig"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--target_label", type=int, default=0)
    p.add_argument("--t2_src", required=True, help="path to T2-phase-transition/src")
    p.add_argument("--dataset_path", default="data/cifar10", help="must contain 'data'")
    p.add_argument("--run_name", required=True, help="record/<run_name> will be created")
    args = p.parse_args()

    # BackdoorBench imports (resolve because we run inside its checkout)
    from utils.aggregate_block.dataset_and_transform_generate import dataset_and_transform_generate
    from utils.bd_dataset_v2 import prepro_cls_DatasetBD_v2
    from utils.save_load_attack import save_attack_result

    # 1. our checkpoint -> torchvision resnet18 state_dict
    raw = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    sd = remap_state_dict(raw)

    # 2. our trigger fn (operates on [0,1] CHW tensor)
    triggers = load_t2_module(args.t2_src, args.trigger and "triggers")
    trigger_fn = triggers.build_trigger(args.trigger, {})

    # 3. clean CIFAR-10 test set, BackdoorBench style
    class A: pass
    a = A(); a.dataset = "cifar10"; a.dataset_path = args.dataset_path; a.img_size = [32,32,3]
    (_, _, _, test_ds_no_tf, _, _) = dataset_and_transform_generate(a)

    # 4. poisoned test set: apply OUR trigger to every non-target sample
    bd_test = prepro_cls_DatasetBD_v2(test_ds_no_tf)   # save_folder_path=None -> RAM
    n_pois = 0
    for idx in range(len(test_ds_no_tf)):
        img, label = test_ds_no_tf[idx]                # img: PIL, label: int
        if label == args.target_label:
            continue                                    # all2one: skip native-target (ASR convention)
        t = pil_to_chw01(img)
        triggered = trigger_fn(t)                       # [0,1] CHW
        bd_img = chw01_to_uint8_hwc(triggered)          # uint8 HWC for set_one_bd_sample
        bd_test.set_one_bd_sample(idx, bd_img, args.target_label, label)
        n_pois += 1
    print(f"poisoned {n_pois} / {len(test_ds_no_tf)} test samples")

    # 5. serialize
    out = Path("record") / args.run_name
    out.mkdir(parents=True, exist_ok=True)
    save_attack_result(
        model_name="resnet18",
        num_classes=10,
        model=sd,
        data_path=args.dataset_path,            # must contain 'data'
        img_size=[32,32,3],
        clean_data="cifar10",
        bd_test=bd_test,
        save_path=str(out),                     # contains 'record'
        bd_train=None,
    )
    print(f"wrote {out}/attack_result.pt")

    # 6. sanity: load back, eval raw-model ASR (should be high) — quick check
    from utils.save_load_attack import load_attack_result
    from utils.aggregate_block.model_trainer_generate import generate_cls_model
    res = load_attack_result(str(out / "attack_result.pt"))
    net = generate_cls_model("resnet18", 10)
    net.load_state_dict(res["model"]); net.eval()
    from torch.utils.data import DataLoader
    dl = DataLoader(res["bd_test"], batch_size=256, shuffle=False)
    succ = tot = 0
    with torch.no_grad():
        for batch in dl:
            x = batch[0]; pred = net(x).argmax(1)
            succ += (pred == args.target_label).sum().item(); tot += x.shape[0]
    print(f"sanity raw-model ASR on bd_test = {succ/max(tot,1):.3f} (expect high, >0.8)")


if __name__ == "__main__":
    main()
