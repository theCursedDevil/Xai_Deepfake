# xception_model.py
# XceptionNet deepfake detector with strict checkpoint verification,
# Apple Silicon MPS / CUDA / CPU support, and calibrated probability output.

from __future__ import annotations

from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
from tqdm import tqdm

try:
    import timm
except ImportError as exc:
    raise ImportError("Install timm: pip install timm") from exc

from . import config


# ---------------------------------------------------------------------------
# Preprocessing (ImageNet statistics matching pytorchcv Xception training)
# ---------------------------------------------------------------------------
_TRANSFORM = transforms.Compose([
    transforms.Resize((config.FACE_IMAGE_SIZE, config.FACE_IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=config.IMAGENET_MEAN, std=config.IMAGENET_STD),
])


# ---------------------------------------------------------------------------
# Exact Xception architecture matching model_v3.pth (288/288 keys, strict=True)
# ---------------------------------------------------------------------------
class _DwsConv(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        self.dw_conv = nn.Conv2d(
            in_ch, in_ch, kernel_size=3, stride=stride, padding=1, groups=in_ch, bias=False
        )
        self.pw_conv = nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=1, padding=0, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pw_conv(self.dw_conv(x))


class _ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, k: int, stride: int = 1, padding: int = 0):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=k, stride=stride, padding=padding, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.ReLU(inplace=False)

    def forward(self, x: torch.Tensor, activate: bool = True) -> torch.Tensor:
        x = self.bn(self.conv(x))
        return self.act(x) if activate else x


class _DwsConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, pre_act: bool = True):
        super().__init__()
        self.pre_act = pre_act
        self.act = nn.ReLU(inplace=False)
        self.conv = _DwsConv(in_ch, out_ch)
        self.bn = nn.BatchNorm2d(out_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.pre_act:
            x = self.act(x)
        return self.bn(self.conv(x))


class _PostActDwsConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.conv = _DwsConv(in_ch, out_ch)
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.ReLU(inplace=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.conv(x)))


class _XceptionInitBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = _ConvBlock(3, 32, k=3, stride=2, padding=0)
        self.conv2 = _ConvBlock(32, 64, k=3, stride=1, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv2(self.conv1(x))


class _XceptionDownUnit(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, grow_first: bool = True, pre_act_first: bool = True):
        super().__init__()
        mid_ch = out_ch if grow_first else in_ch
        self.identity_conv = _ConvBlock(in_ch, out_ch, k=1, stride=2, padding=0)
        self.body = nn.Sequential()
        self.body.add_module("block1", _DwsConvBlock(in_ch, mid_ch, pre_act=pre_act_first))
        self.body.add_module("block2", _DwsConvBlock(mid_ch, out_ch, pre_act=True))
        self.pool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.identity_conv(x, activate=False)
        out = self.pool(self.body(x))
        return identity + out


class _XceptionMiddleUnit(nn.Module):
    def __init__(self, ch: int = 728):
        super().__init__()
        self.body = nn.Sequential()
        self.body.add_module("block1", _DwsConvBlock(ch, ch, pre_act=True))
        self.body.add_module("block2", _DwsConvBlock(ch, ch, pre_act=True))
        self.body.add_module("block3", _DwsConvBlock(ch, ch, pre_act=True))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.body(x)


class _XceptionFinalBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = _PostActDwsConvBlock(1024, 1536)
        self.conv2 = _PostActDwsConvBlock(1536, 2048)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv2(self.conv1(x))


class _XceptionBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.init_block = _XceptionInitBlock()

        self.stage1 = nn.Sequential()
        self.stage1.add_module("unit1", _XceptionDownUnit(64, 128, grow_first=True, pre_act_first=False))

        self.stage2 = nn.Sequential()
        self.stage2.add_module("unit1", _XceptionDownUnit(128, 256, grow_first=True, pre_act_first=True))

        self.stage3 = nn.Sequential()
        self.stage3.add_module("unit1", _XceptionDownUnit(256, 728, grow_first=True, pre_act_first=True))
        for idx in range(2, 10):
            self.stage3.add_module(f"unit{idx}", _XceptionMiddleUnit(728))

        self.stage4 = nn.Sequential()
        self.stage4.add_module("unit1", _XceptionDownUnit(728, 1024, grow_first=False, pre_act_first=True))

        self.final_block = _XceptionFinalBlock()
        self.pool = nn.AdaptiveAvgPool2d(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.init_block(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        x = self.final_block(x)
        return self.pool(x).flatten(1)


class _BinaryHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.b1 = nn.BatchNorm1d(2048)
        self.d1 = nn.Dropout(0.5)
        self.l = nn.Linear(2048, 512)
        self.act = nn.ReLU(inplace=False)
        self.b2 = nn.BatchNorm1d(512)
        self.d2 = nn.Dropout(0.5)
        self.o = nn.Linear(512, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.d1(self.b1(x))
        x = self.act(self.l(x))
        x = self.d2(self.b2(x))
        return self.o(x)


class XceptionDeepfakeNet(nn.Module):
    """
    Exact PyTorch architecture matching model_v3.pth (`base.0.*` + `h1.*`).
    Outputs 2-class symmetric logits `[-0.5*z, +0.5*z]` so softmax matches
    `[1 - sigmoid(z), sigmoid(z)]` and both class 0 (Real) and class 1 (Fake)
    remain differentiable for GradCAM++ and SHAP.
    """

    def __init__(self):
        super().__init__()
        self.base = nn.ModuleList([_XceptionBackbone()])
        self.h1 = _BinaryHead()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.base[0](x)
        z = self.h1(feats)
        return torch.cat([-0.5 * z, 0.5 * z], dim=-1)


def _is_v3_checkpoint(state: dict) -> bool:
    return any(k.startswith("base.0.init_block.") for k in state) and "h1.o.weight" in state


def build_xception(
    weights_path: str | None = config.XCEPTION_WEIGHTS,
    device: str = config.DEVICE,
) -> nn.Module:
    """
    Build XceptionNet for binary deepfake detection (0=Real, 1=Fake).
    Strictly verifies checkpoint key alignment when `weights_path` is provided.
    """
    if weights_path is None:
        model = timm.create_model("legacy_xception", pretrained=True, num_classes=2)
        print("[XceptionNet] Loaded ImageNet-pretrained legacy_xception (random 2-class head)")
        return model.to(device).eval()

    ckpt_file = Path(weights_path)
    if not ckpt_file.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_file}")

    ckpt = torch.load(str(ckpt_file), map_location="cpu", weights_only=True)
    state = ckpt.get("model_state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
    if not isinstance(state, dict):
        raise ValueError(f"Unsupported checkpoint format in {ckpt_file}")

    if _is_v3_checkpoint(state):
        model = XceptionDeepfakeNet()
    else:
        model = timm.create_model("legacy_xception", pretrained=False, num_classes=2)

    incompatible = model.load_state_dict(state, strict=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(
            f"Checkpoint mismatch! missing={len(incompatible.missing_keys)}, "
            f"unexpected={len(incompatible.unexpected_keys)}"
        )

    print(f"[XceptionNet] Strictly loaded {len(state)} tensors from {ckpt_file.name}")
    return model.to(device).eval()


def preprocess_faces(face_crops: list[np.ndarray]) -> torch.Tensor:
    """Convert uint8 RGB face crops (H, W, 3) into a normalized (N, 3, 299, 299) tensor."""
    if not face_crops:
        raise ValueError("face_crops cannot be empty")
    tensors = []
    for crop in face_crops:
        pil = Image.fromarray(crop.astype(np.uint8))
        tensors.append(_TRANSFORM(pil))
    return torch.stack(tensors, dim=0)


@torch.no_grad()
def run_inference(
    model: nn.Module,
    face_tensor: torch.Tensor,
    device: str = config.DEVICE,
    label: str = "",
    threshold: float = config.CLASSIFICATION_THRESHOLD,
) -> dict:
    """Run batched inference and return logits, probabilities, and frame/video predictions."""
    model.eval()
    all_logits = []
    n_samples = face_tensor.shape[0]
    bs = config.BATCH_SIZE

    iterator = range(0, n_samples, bs)
    if n_samples > bs:
        iterator = tqdm(iterator, desc=f"Inference [{label}]", unit="batch")

    for start in iterator:
        batch = face_tensor[start:start + bs].to(device)
        all_logits.append(model(batch).cpu())

    logits_np = torch.cat(all_logits, dim=0).numpy()
    probs_np = torch.softmax(torch.from_numpy(logits_np), dim=-1).numpy()
    fake_scores = probs_np[:, 1]
    mean_fake = float(np.mean(fake_scores))

    return {
        "logits": logits_np,
        "probs": probs_np,
        "fake_scores": fake_scores,
        "pred_labels": (fake_scores >= threshold).astype(int),
        "video_fake_prob": mean_fake,
        "video_pred_label": int(mean_fake >= threshold),
        "video_pred_name": "FAKE" if mean_fake >= threshold else "REAL",
    }


def get_target_layer(model: nn.Module, layer_path: str | None = config.GRADCAM_TARGET_LAYER) -> nn.Module:
    """Resolve the GradCAM++ target layer, falling back to the last spatial Conv2d."""
    if layer_path:
        modules = dict(model.named_modules())
        if layer_path in modules:
            return modules[layer_path]

    if hasattr(model, "act4"):
        return model.act4

    target = None
    for _, module in model.named_modules():
        if isinstance(module, nn.Conv2d):
            target = module
    if target is None:
        raise RuntimeError("Could not locate a target layer for GradCAM++.")
    return target
