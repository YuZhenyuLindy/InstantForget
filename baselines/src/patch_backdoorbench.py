"""Patch a BackdoorBench checkout so its resnet18 matches our CIFAR-trained checkpoints
and NPD accepts resnet18. Run ONCE from inside the BackdoorBench root:

    cd BackdoorBench
    python <this>/patch_backdoorbench.py

Four edits:
1. utils/aggregate_block/model_trainer_generate.py — the resnet18 branch builds torchvision
   resnet18 with the ImageNet stem (7x7 stride-2 conv + maxpool). Our checkpoints use the
   CIFAR stem (3x3 stride-1, no maxpool). We inject a stem patch so conv1 shape matches and
   accuracy is correct on 32x32 inputs.
2. defense/npd.py — relax `assert args.model == "preactresnet18"` to also allow resnet18.
3. defense/rnp.py — its local `get_rnp_network` helper may not recognize resnet18 even
   when the global BackdoorBench model factory does. We route resnet18 through the patched
   global factory.
4. defense/anp.py — its local `get_anp_network` helper may not recognize resnet18.
   We build a torchvision ResNet-18 with the provided ANP norm_layer and the same CIFAR
   stem as our checkpoints.

Coverage note: the other defenses we run (clp, nc, ft, ft-sam, sau, fst) build their model
through the global generate_cls_model factory, so edit #1 already covers them — no extra
patch is needed. If a NEWLY added defense errors at model-build time (it has its own local
get_<name>_network helper that doesn't know resnet18), add a small factory route mirroring
patch_rnp() above (route resnet18 through generate_cls_model).

Idempotent: re-running detects the marker and skips.
"""
from __future__ import annotations
import re
import sys
from pathlib import Path

MARK = "# [INSTAFORGET-PATCH]"
RNP_MARK = "# [INSTAFORGET-RNP-RESNET18-PATCH]"
ANP_MARK = "# [INSTAFORGET-ANP-RESNET18-PATCH]"


def patch_model_generate():
    f = Path("utils/aggregate_block/model_trainer_generate.py")
    if not f.exists():
        print(f"[skip] {f} not found"); return False
    s = f.read_text()
    if MARK in s:
        print(f"[ok] {f} already patched"); return True
    # find the resnet18 branch and inject stem patch after net is built
    anchor = "        from torchvision.models.resnet import resnet18\n        net = resnet18(num_classes=num_classes, **kwargs)"
    if anchor not in s:
        print(f"[WARN] anchor not found in {f}; patch manually. Looking for resnet18 branch.")
        return False
    inject = anchor + f"""
        {MARK} CIFAR stem to match InstantForget checkpoints
        import torch.nn as _nn
        net.conv1 = _nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        net.maxpool = _nn.Identity()"""
    s = s.replace(anchor, inject)
    f.write_text(s)
    print(f"[patched] {f} (resnet18 CIFAR stem)")
    return True


def patch_npd():
    f = Path("defense/npd.py")
    if not f.exists():
        print(f"[skip] {f} not found"); return False
    s = f.read_text()
    if MARK in s:
        print(f"[ok] {f} already patched"); return True
    target = 'assert args.model == "preactresnet18", "Only support preactresnet18"'
    if target not in s:
        print(f"[WARN] npd assert line not found verbatim in {f}; patch manually.")
        return False
    # IMPORTANT: keep the SAME line (and thus the same indentation) — only change the
    # condition. Do NOT inject a newline, or the assert's indentation breaks (it sits
    # inside a class method body at 8-space indent).
    repl = ('assert args.model in ("preactresnet18", "resnet18"), '
            f'"Only support preactresnet18/resnet18"  {MARK}')
    s = s.replace(target, repl)
    f.write_text(s)
    print(f"[patched] {f} (npd allows resnet18)")
    return True


def patch_rnp():
    f = Path("defense/rnp.py")
    if not f.exists():
        print(f"[skip] {f} not found")
        return False
    s = f.read_text()
    # Repair any older bad insertions before re-inserting a known-good block.
    # Some BackdoorBench versions have the final raise inside an else branch, so a
    # previous line-based replacement could leave a second malformed resnet18 block.
    s = re.sub(
        r"\n[ \t]*if model_name == 'resnet18':\n"
        r"(?:[ \t]*# \[INSTAFORGET-RNP-RESNET18-PATCH\]\n)?"
        r"(?:[ \t]*from utils\.aggregate_block\.model_trainer_generate import generate_cls_model\n)?"
        r"(?:[ \t]*return generate_cls_model\('resnet18', num_classes\)\n)?",
        "\n",
        s,
    )
    # If an older replacement inserted the resnet18 branch inside an `else`, removing
    # the malformed block can leave `else:` with no indented body. Drop that dangling
    # else and keep the original raise at function indentation.
    s = re.sub(
        r"\n    else:\n(?:[ \t]*\n)*    (raise SystemError\('NO valid model match in function generate_cls_model!'\))",
        r"\n    \1",
        s,
        count=1,
    )
    insert = (
        "    if model_name == 'resnet18':\n"
        f"        {RNP_MARK}\n"
        "        from utils.aggregate_block.model_trainer_generate import generate_cls_model\n"
        "        return generate_cls_model('resnet18', num_classes)\n"
    )
    m = re.search(r"def get_rnp_network\([\s\S]*?\):\n", s)
    if m is not None:
        s = s[:m.end()] + insert + s[m.end():]
    else:
        target = "raise SystemError('NO valid model match in function generate_cls_model!')"
        if target not in s:
            print(f"[WARN] RNP model-factory function not found in {f}; patch manually.")
            return False
        repl = f"""if model_name == 'resnet18':
        {RNP_MARK}
        from utils.aggregate_block.model_trainer_generate import generate_cls_model
        return generate_cls_model('resnet18', num_classes)
    {target}"""
        s = s.replace(target, repl, 1)
    f.write_text(s)
    print(f"[patched] {f} (rnp accepts resnet18 via patched global factory)")
    return True


def patch_anp():
    f = Path("defense/anp.py")
    if not f.exists():
        print(f"[skip] {f} not found")
        return False
    s = f.read_text()
    s = re.sub(
        r"\n[ \t]*if model_name == 'resnet18':\n"
        r"(?:[ \t]*# \[INSTAFORGET-ANP-RESNET18-PATCH\]\n)?"
        r"(?:[ \t]*from torchvision\.models\.resnet import resnet18\n)?"
        r"(?:[ \t]*import torch\.nn as _nn\n)?"
        r"(?:[ \t]*net = resnet18\(num_classes=num_classes, norm_layer=norm_layer, \*\*kwargs\)\n)?"
        r"(?:[ \t]*net\.conv1 = _nn\.Conv2d\(3, 64, kernel_size=3, stride=1, padding=1, bias=False\)\n)?"
        r"(?:[ \t]*net\.maxpool = _nn\.Identity\(\)\n)?"
        r"(?:[ \t]*return net\n)?",
        "\n",
        s,
    )
    insert = (
        "    if model_name == 'resnet18':\n"
        f"        {ANP_MARK}\n"
        "        from torchvision.models.resnet import resnet18\n"
        "        import torch.nn as _nn\n"
        "        net = resnet18(num_classes=num_classes, norm_layer=norm_layer, **kwargs)\n"
        "        net.conv1 = _nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)\n"
        "        net.maxpool = _nn.Identity()\n"
        "        return net\n"
    )
    m = re.search(r"def get_anp_network\([\s\S]*?\):\n", s)
    if m is None:
        target = "raise SystemError('NO valid model match in function generate_cls_model!')"
        if target not in s:
            print(f"[WARN] ANP model-factory function not found in {f}; patch manually.")
            return False
        repl = insert + f"    {target}"
        s = s.replace(target, repl, 1)
    else:
        s = s[:m.end()] + insert + s[m.end():]
    f.write_text(s)
    print(f"[patched] {f} (anp accepts CIFAR-stem resnet18 with ANP norm layer)")
    return True


if __name__ == "__main__":
    ok1 = patch_model_generate()
    ok2 = patch_npd()
    ok3 = patch_rnp()
    ok4 = patch_anp()
    print("\nResult:",
          "stem", "OK" if ok1 else "MANUAL",
          "| npd", "OK" if ok2 else "MANUAL",
          "| rnp", "OK" if ok3 else "MANUAL",
          "| anp", "OK" if ok4 else "MANUAL")
    if not (ok1 and ok2 and ok3 and ok4):
        print("Some patches need manual application — see warnings above.")
        sys.exit(1)
