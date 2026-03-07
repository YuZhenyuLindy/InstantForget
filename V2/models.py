"""
Multi-architecture model module for InstantForget ECCV experiments.
Supports: ResNet-18, VGG-16, WideResNet-28-10, ViT (via timm).
All models expose a unified interface: features(x) -> flat features, classifier(h) -> logits.
"""
import torch
import torch.nn as nn
import torchvision.models as tv_models
from typing import Tuple


# ============================================================
# Unified wrapper: exposes .features(x) and .classifier(h)
# ============================================================
class UnifiedModel(nn.Module):
    """Wraps any backbone to expose .features() and .classifier()."""
    def __init__(self, feature_extractor: nn.Module, classifier: nn.Module, feature_dim: int):
        super().__init__()
        self.feature_extractor = feature_extractor
        self.classifier = classifier
        self.feature_dim = feature_dim

    def features(self, x):
        h = self.feature_extractor(x)
        return h.view(h.size(0), -1)

    def forward(self, x):
        h = self.features(x)
        return self.classifier(h)


# ============================================================
# ResNet-18
# ============================================================
def build_resnet18(num_classes: int, input_channels: int = 3, input_size: int = 32):
    """Build ResNet-18, adapted for small images (CIFAR-style)."""
    model = tv_models.resnet18(weights=None)

    # Adapt for small input images
    if input_size <= 32:
        model.conv1 = nn.Conv2d(input_channels, 64, kernel_size=3, stride=1, padding=1, bias=False)
        model.maxpool = nn.Identity()
    elif input_channels != 3:
        model.conv1 = nn.Conv2d(input_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)

    feature_dim = model.fc.in_features
    model.fc = nn.Identity()

    extractor = model
    classifier = nn.Linear(feature_dim, num_classes)

    return UnifiedModel(extractor, classifier, feature_dim)


# ============================================================
# VGG-16
# ============================================================
def build_vgg16(num_classes: int, input_channels: int = 3, input_size: int = 32):
    """Build VGG-16 adapted for CIFAR-style images."""
    model = tv_models.vgg16_bn(weights=None)

    # Adapt first conv for different input channels
    if input_channels != 3:
        model.features[0] = nn.Conv2d(input_channels, 64, kernel_size=3, padding=1)

    # VGG16 has 5 MaxPool2d layers, each halving spatial dims.
    # For 28x28 input: 28→14→7→3→1→0 (crashes at last pool).
    # Fix: pad small images to 32x32 so 32→16→8→4→2→1 works.
    layers = []
    if input_size < 32:
        pad = (32 - input_size) // 2
        pad_extra = (32 - input_size) % 2
        layers.append(nn.ZeroPad2d((pad, pad + pad_extra, pad, pad + pad_extra)))
    layers.extend([model.features, nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten()])

    feature_extractor = nn.Sequential(*layers)
    feature_dim = 512
    classifier = nn.Sequential(
        nn.Linear(feature_dim, 4096),
        nn.ReLU(True),
        nn.Dropout(0.5),
        nn.Linear(4096, 4096),
        nn.ReLU(True),
        nn.Dropout(0.5),
        nn.Linear(4096, num_classes)
    )

    return UnifiedModel(feature_extractor, classifier, feature_dim)


# ============================================================
# WideResNet-28-10
# ============================================================
class WideBasicBlock(nn.Module):
    def __init__(self, in_planes, planes, dropout_rate, stride=1):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(in_planes)
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=3, padding=1, bias=False)
        self.dropout = nn.Dropout(p=dropout_rate)
        self.bn2 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != planes:
            self.shortcut = nn.Conv2d(in_planes, planes, kernel_size=1, stride=stride, bias=False)

    def forward(self, x):
        out = self.dropout(self.conv1(torch.relu(self.bn1(x))))
        out = self.conv2(torch.relu(self.bn2(out)))
        out += self.shortcut(x)
        return out


class WideResNet(nn.Module):
    def __init__(self, depth=28, widen_factor=10, dropout_rate=0.3, num_classes=10,
                 input_channels=3):
        super().__init__()
        n_channels = [16, 16 * widen_factor, 32 * widen_factor, 64 * widen_factor]
        assert (depth - 4) % 6 == 0, 'depth should be 6n+4'
        n = (depth - 4) // 6

        self.conv1 = nn.Conv2d(input_channels, n_channels[0], kernel_size=3, stride=1,
                               padding=1, bias=False)
        self.layer1 = self._make_layer(WideBasicBlock, n_channels[0], n_channels[1], n, dropout_rate, stride=1)
        self.layer2 = self._make_layer(WideBasicBlock, n_channels[1], n_channels[2], n, dropout_rate, stride=2)
        self.layer3 = self._make_layer(WideBasicBlock, n_channels[2], n_channels[3], n, dropout_rate, stride=2)
        self.bn = nn.BatchNorm2d(n_channels[3])
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.feature_dim = n_channels[3]
        self.fc = nn.Linear(self.feature_dim, num_classes)

    def _make_layer(self, block, in_planes, planes, num_blocks, dropout_rate, stride):
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for s in strides:
            layers.append(block(in_planes, planes, dropout_rate, s))
            in_planes = planes
        return nn.Sequential(*layers)

    def features(self, x):
        out = self.conv1(x)
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = torch.relu(self.bn(out))
        out = self.avgpool(out)
        return out.view(out.size(0), -1)

    def forward(self, x):
        h = self.features(x)
        return self.fc(h)


def build_wrn2810(num_classes: int, input_channels: int = 3, input_size: int = 32):
    model = WideResNet(depth=28, widen_factor=10, num_classes=num_classes,
                       input_channels=input_channels)
    feature_dim = model.feature_dim
    # Wrap in UnifiedModel interface
    class WRNFeatures(nn.Module):
        def __init__(self, wrn):
            super().__init__()
            self.wrn = wrn
        def forward(self, x):
            return self.wrn.features(x)

    extractor = WRNFeatures(model)
    classifier = model.fc
    return UnifiedModel(extractor, classifier, feature_dim)


# ============================================================
# ViT (Vision Transformer) via timm if available, else simple ViT
# ============================================================
def build_vit(num_classes: int, input_channels: int = 3, input_size: int = 32):
    """Build a small ViT model. Uses timm if available, else fallback to simple ViT."""
    try:
        import timm
        model = timm.create_model('vit_tiny_patch4_32', pretrained=False,
                                  num_classes=num_classes, in_chans=input_channels,
                                  img_size=input_size)
        # Wrap
        feature_dim = model.head.in_features
        class ViTFeatures(nn.Module):
            def __init__(self, vit):
                super().__init__()
                self.vit = vit
                self.vit.head = nn.Identity()
            def forward(self, x):
                return self.vit(x)

        extractor = ViTFeatures(model)
        classifier = nn.Linear(feature_dim, num_classes)
        return UnifiedModel(extractor, classifier, feature_dim)

    except ImportError:
        print("[WARNING] timm not installed. Building simple ViT.")
        return _build_simple_vit(num_classes, input_channels, input_size)


class SimpleViT(nn.Module):
    """Minimal Vision Transformer for small images."""
    def __init__(self, image_size=32, patch_size=4, num_classes=10, dim=256,
                 depth=6, heads=8, mlp_dim=512, channels=3):
        super().__init__()
        assert image_size % patch_size == 0
        num_patches = (image_size // patch_size) ** 2
        patch_dim = channels * patch_size * patch_size

        self.patch_size = patch_size
        self.patch_embed = nn.Linear(patch_dim, dim)
        self.cls_token = nn.Parameter(torch.randn(1, 1, dim))
        self.pos_embed = nn.Parameter(torch.randn(1, num_patches + 1, dim))
        encoder_layer = nn.TransformerEncoderLayer(d_model=dim, nhead=heads,
                                                   dim_feedforward=mlp_dim,
                                                   batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=depth)
        self.norm = nn.LayerNorm(dim)
        self.feature_dim = dim
        self.fc = nn.Linear(dim, num_classes)

    def features(self, x):
        B, C, H, W = x.shape
        p = self.patch_size
        x = x.unfold(2, p, p).unfold(3, p, p)  # B, C, nH, nW, p, p
        x = x.contiguous().view(B, -1, C * p * p)  # B, num_patches, patch_dim
        x = self.patch_embed(x)
        cls = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls, x], dim=1)
        x = x + self.pos_embed
        x = self.transformer(x)
        x = self.norm(x[:, 0])  # CLS token
        return x

    def forward(self, x):
        h = self.features(x)
        return self.fc(h)


def _build_simple_vit(num_classes, input_channels, input_size):
    model = SimpleViT(image_size=input_size, patch_size=4, num_classes=num_classes,
                      dim=256, depth=6, heads=8, mlp_dim=512, channels=input_channels)
    class SVFeatures(nn.Module):
        def __init__(self, vit):
            super().__init__()
            self.vit = vit
        def forward(self, x):
            return self.vit.features(x)

    extractor = SVFeatures(model)
    classifier = model.fc
    return UnifiedModel(extractor, classifier, model.feature_dim)


# ============================================================
# Factory
# ============================================================
ARCH_REGISTRY = {
    'resnet18': build_resnet18,
    'vgg16': build_vgg16,
    'wrn2810': build_wrn2810,
    'vit': build_vit,
}

def build_model(arch: str, num_classes: int, input_channels: int = 3,
                input_size: int = 32) -> UnifiedModel:
    """Build a model by architecture name."""
    if arch not in ARCH_REGISTRY:
        raise ValueError(f"Unknown arch: {arch}. Choose from: {list(ARCH_REGISTRY.keys())}")
    return ARCH_REGISTRY[arch](num_classes, input_channels, input_size)
