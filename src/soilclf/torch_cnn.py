"""PyTorch port of the MobileNetV2 transfer-learning model.

Same frozen split (reports/manifest.csv), same image loader, same two-phase recipe as the
Keras model in `cnn.py`:

1. Head training: backbone frozen, Adam(lr_head), class-weighted loss.
2. Fine-tuning: the last `torch.finetune_blocks` feature blocks become trainable with
   Adam(lr_finetune). Every BatchNorm layer stays frozen and in inference mode, which is
   the fix for the fine-tuning collapse found in the Keras version.

Early stopping monitors validation loss and restores the best weights, per phase.
Optional mixed precision (`torch.amp`) on CUDA.

Differences from the Keras model that can move the numbers:
- ImageNet weights come from torchvision (IMAGENET1K_V1), not Keras, and use ImageNet
  mean/std normalization instead of scaling to [-1, 1].
- Augmentation uses torchvision transforms. Rotation and zoom fill with black, while the
  Keras layers reflect the image at the border.
"""
from __future__ import annotations

import copy
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from .cnn import _class_weights, _plot_history, load_split
from .metrics import classification_metrics, environment, plot_confusion, save_json, summary_line

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def get_device(name: str | None = None) -> torch.device:
    if name and name != "auto":
        return torch.device(name)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def amp_dtype(device: torch.device) -> torch.dtype:
    return torch.float16 if device.type == "cuda" else torch.bfloat16


def set_seed(seed: int) -> None:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    # Some CUDA kernels (e.g. adaptive pooling backward) have no deterministic version: warn, don't fail.
    torch.use_deterministic_algorithms(True, warn_only=True)


class SoilMobileNetV2(nn.Module):
    """MobileNetV2 backbone + global average pooling + dropout + linear head.

    Input: float tensor (N, 3, H, W), raw RGB in [0, 255]. Normalization is inside the model,
    so callers never have to know about ImageNet mean/std (no train/serve skew).
    """

    def __init__(self, num_classes: int, dropout: float, pretrained: bool = True):
        super().__init__()
        from torchvision.models import MobileNet_V2_Weights, mobilenet_v2

        net = mobilenet_v2(weights=MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None)
        self.features = net.features
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(net.last_channel, num_classes)
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1) * 255.0)
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1) * 255.0)
        self.freeze_bn = True
        self.freeze_backbone()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = (x - self.mean) / self.std
        x = self.pool(self.features(x)).flatten(1)
        return self.classifier(self.dropout(x))

    def freeze_backbone(self) -> None:
        for p in self.features.parameters():
            p.requires_grad = False

    def unfreeze_top(self, n_blocks: int) -> None:
        """Make the last n_blocks feature blocks trainable, except their BatchNorm layers.

        torchvision's `features` has 19 blocks. The last 4 (blocks 15-17 + the final 1x1 conv)
        match the Keras setting `finetune_layers: 30` (Conv_1 + blocks 14-16).
        """
        self.freeze_backbone()
        blocks = list(self.features)[-n_blocks:] if n_blocks > 0 else []
        for block in blocks:
            for m in block.modules():
                if isinstance(m, nn.BatchNorm2d):
                    continue
                for p in m.parameters(recurse=False):
                    p.requires_grad = True

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze_bn:
            # BatchNorm always uses the ImageNet running statistics. `features` has no dropout,
            # so eval mode changes nothing else there.
            self.features.eval()
        return self


def batchnorm_layers(model: SoilMobileNetV2) -> list[nn.BatchNorm2d]:
    return [m for m in model.features.modules() if isinstance(m, nn.BatchNorm2d)]


def count_params(model: nn.Module, trainable_only: bool = False) -> int:
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad or not trainable_only))


def augmenter():
    """Per-image augmentation on uint8 CHW tensors, close to the Keras augmentation."""
    from torchvision.transforms import InterpolationMode, v2

    return v2.Compose([
        v2.RandomHorizontalFlip(),
        v2.RandomVerticalFlip(),
        # Keras RandomRotation(0.1) = +/-0.1 of a full turn = +/-36 degrees; RandomZoom(0.15).
        v2.RandomAffine(degrees=36, scale=(0.85, 1.15), interpolation=InterpolationMode.BILINEAR),
        v2.ColorJitter(contrast=0.15),
    ])


class ArrayDataset(torch.utils.data.Dataset):
    def __init__(self, x: np.ndarray, y: np.ndarray, transform=None):
        # x: (N, H, W, 3) uint8 from images.load_batch
        self.x = torch.from_numpy(np.ascontiguousarray(x.transpose(0, 3, 1, 2)))
        self.y = torch.from_numpy(np.asarray(y, dtype=np.int64))
        self.transform = transform

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, i: int):
        img = self.x[i]
        if self.transform is not None:
            img = self.transform(img)
        return img.float(), self.y[i]


def make_loader(x: np.ndarray, y: np.ndarray, batch_size: int, seed: int, train: bool,
                device: torch.device) -> torch.utils.data.DataLoader:
    ds = ArrayDataset(x, y, augmenter() if train else None)
    g = torch.Generator().manual_seed(seed)
    return torch.utils.data.DataLoader(ds, batch_size=batch_size, shuffle=train, generator=g,
                                       num_workers=0, pin_memory=device.type == "cuda")


def to_tensor(images: np.ndarray, device: torch.device) -> torch.Tensor:
    """(N, H, W, 3) uint8/float RGB -> (N, 3, H, W) float32 on device."""
    return torch.from_numpy(np.ascontiguousarray(images.transpose(0, 3, 1, 2))).float().to(device)


def run_epoch(model, loader, device, optimizer=None, scaler=None, class_w=None, amp=False):
    """One pass over loader. Trains if an optimizer is given. Returns (mean loss, accuracy).

    The training loss is class-weighted the way Keras `class_weight` does it: per-sample
    weights, then a plain mean over the batch. Validation loss is unweighted, as in Keras.
    """
    training = optimizer is not None
    model.train(training)
    total, correct, n = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for xb, yb in loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=amp_dtype(device), enabled=amp):
                logits = model(xb)
            per_sample = nn.functional.cross_entropy(logits.float(), yb, reduction="none")
            if training and class_w is not None:
                loss = (per_sample * class_w[yb]).mean()
            else:
                loss = per_sample.mean()
            if training:
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            total += loss.item() * len(yb)
            correct += (logits.argmax(1) == yb).sum().item()
            n += len(yb)
    return total / n, correct / n


def fit_phase(model, tr_loader, va_loader, device, epochs: int, lr: float, patience: int,
              class_w, amp: bool, phase: str, history: dict) -> None:
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(params, lr=lr, eps=1e-7)  # Keras Adam epsilon
    scaler = torch.amp.GradScaler(device.type, enabled=amp)
    best_loss, best_state, wait = float("inf"), None, 0
    for epoch in range(epochs):
        t0 = time.perf_counter()
        loss, acc = run_epoch(model, tr_loader, device, optimizer, scaler, class_w, amp)
        val_loss, val_acc = run_epoch(model, va_loader, device, amp=amp)
        seconds = time.perf_counter() - t0
        for k, v in (("loss", loss), ("accuracy", acc), ("val_loss", val_loss),
                     ("val_accuracy", val_acc), ("epoch_seconds", seconds)):
            history.setdefault(k, []).append(float(v))
        history.setdefault("phase", []).append(phase)
        print(f"[{phase}] epoch {epoch + 1}/{epochs}: loss {loss:.4f} acc {acc:.3f} "
              f"val_loss {val_loss:.4f} val_acc {val_acc:.3f} ({seconds:.1f}s)")
        if val_loss < best_loss:
            best_loss, best_state, wait = val_loss, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= patience:
                print(f"[{phase}] early stopping, restoring best epoch (val_loss {best_loss:.4f})")
                break
    if best_state is not None:
        model.load_state_dict(best_state)


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def device_info(device: torch.device) -> dict:
    info = {"device": str(device), "torch": torch.__version__}
    try:
        import torchvision

        info["torchvision"] = torchvision.__version__
    except ImportError:
        pass
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(device)
        info.update({"gpu": props.name, "gpu_memory_gb": round(props.total_memory / 2**30, 2),
                     "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version()})
    else:
        info["cpu_threads"] = torch.get_num_threads()
    return info


def train(manifest: pd.DataFrame, cfg: dict, pretrained: bool = True, amp: bool | None = None,
          device: str | None = None) -> Path:
    t, d, seed = cfg["train"], cfg["data"], cfg["seed"]
    tc = cfg.get("torch", {})
    dev = get_device(device or tc.get("device"))
    amp = bool(tc.get("amp", False) if amp is None else amp) and dev.type == "cuda"
    set_seed(seed)
    classes = d["classes"]
    xtr, ytr = load_split(manifest, cfg, "train")
    xva, yva = load_split(manifest, cfg, "val")
    cw = _class_weights(ytr, len(classes))
    class_w = torch.tensor([cw.get(i, 0.0) for i in range(len(classes))], dtype=torch.float32, device=dev)

    model = SoilMobileNetV2(len(classes), t["dropout"], pretrained).to(dev)
    tr_loader = make_loader(xtr, ytr, t["batch_size"], seed, True, dev)
    va_loader = make_loader(xva, yva, t["batch_size"], seed, False, dev)
    patience = t["early_stopping_patience"]
    history: dict[str, list] = {}

    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
    _sync(dev)
    start = time.perf_counter()
    fit_phase(model, tr_loader, va_loader, dev, t["epochs_head"], t["lr_head"], patience,
              class_w, amp, "head", history)
    blocks = int(tc.get("finetune_blocks", 4))
    if t["epochs_finetune"] > 0 and blocks > 0:
        model.unfreeze_top(blocks)
        fit_phase(model, tr_loader, va_loader, dev, t["epochs_finetune"], t["lr_finetune"], patience,
                  class_w, amp, "finetune", history)
    _sync(dev)
    train_seconds = time.perf_counter() - start

    out = Path(cfg["paths"]["artifacts"]) / "torch_cnn"
    out.mkdir(parents=True, exist_ok=True)
    model_path = out / "model.pt"
    torch.save({"state_dict": model.state_dict(), "classes": list(classes), "dropout": float(t["dropout"]),
                "image_size": int(d["image_size"])}, model_path)
    (out / "labels.json").write_text(json.dumps(classes))

    rep = Path(cfg["paths"]["reports"]) / "torch_cnn"
    summary = {
        "history": history,
        "train_seconds": train_seconds,
        "amp": amp,
        "finetune_blocks": blocks,
        "trainable_params": count_params(model, trainable_only=True),
        "total_params": count_params(model),
        "device_info": device_info(dev),
        "environment": environment(),
    }
    if dev.type == "cuda":
        summary["peak_memory_mb"] = torch.cuda.max_memory_allocated(dev) / 2**20
    save_json(summary, rep / "training.json")
    _plot_history(history, rep / "training_curves.png")
    print(f"Trained in {train_seconds:.1f}s on {dev} (amp={amp})")
    return model_path


def load_model(path: str | Path, device: str | torch.device | None = None) -> SoilMobileNetV2:
    dev = device if isinstance(device, torch.device) else get_device(device)
    ckpt = torch.load(path, map_location=dev, weights_only=True)
    model = SoilMobileNetV2(len(ckpt["classes"]), ckpt["dropout"], pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    return model.to(dev).eval()


@torch.inference_mode()
def predict_proba(model: SoilMobileNetV2, images: np.ndarray, batch_size: int = 32,
                  amp: bool = False) -> np.ndarray:
    """images: (N, H, W, 3) raw RGB. Returns softmax probabilities as float32 numpy."""
    model.eval()
    dev = next(model.parameters()).device
    amp = amp and dev.type == "cuda"
    out = []
    for i in range(0, len(images), batch_size):
        x = to_tensor(images[i:i + batch_size], dev)
        with torch.autocast(device_type=dev.type, dtype=amp_dtype(dev), enabled=amp):
            logits = model(x)
        out.append(torch.softmax(logits.float(), dim=1).cpu().numpy())
    return np.concatenate(out) if out else np.empty((0, len(model.classifier.weight)), dtype=np.float32)


def evaluate(manifest: pd.DataFrame, cfg: dict, model_path: str | Path | None = None,
             amp: bool = False, device: str | None = None) -> dict:
    classes = cfg["data"]["classes"]
    model_path = model_path or Path(cfg["paths"]["artifacts"]) / "torch_cnn" / "model.pt"
    model = load_model(model_path, device or cfg.get("torch", {}).get("device"))
    rep = Path(cfg["paths"]["reports"]) / "torch_cnn"
    results = {}
    for split in ("val", "test"):
        x, y = load_split(manifest, cfg, split)
        probs = predict_proba(model, x, amp=amp)
        m = classification_metrics(y, probs.argmax(1), classes, cfg["evaluate"]["bootstrap_samples"], cfg["seed"])
        thr = cfg["evaluate"]["uncertain_threshold"]
        m["share_below_confidence_threshold"] = float((probs.max(1) < thr).mean())
        m["confidence_threshold"] = thr
        results[split] = m
        print(summary_line(f"PyTorch CNN {split}", m))
    results["amp_inference"] = bool(amp)
    results["device_info"] = device_info(next(model.parameters()).device)
    results["environment"] = environment()
    suffix = "_amp" if amp else ""  # AMP inference is reported next to, not over, the fp32 result
    save_json(results, rep / f"metrics{suffix}.json")
    plot_confusion(results["test"]["confusion_matrix"], classes, rep / f"confusion_matrix{suffix}.png",
                   f"PyTorch CNN - test{' (AMP)' if amp else ''}")
    return results
