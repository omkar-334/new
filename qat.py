# utils/qat.py
from typing import Callable

import torch
import torch.nn as nn
import torch.quantization as tq


# -----------------------
# Model fusion helpers
# -----------------------
def get_default_fuse_list_for_resnet() -> list[list[str]]:
    """
    Minimal top-level fuse list for torchvision ResNet models.
    """
    return [["conv1", "bn1", "relu"]]


def get_fuse_list_resnet_like(model: nn.Module) -> list[list[str]]:
    """
    Returns fuse list covering layer1..layer4 blocks for torchvision resnets.
    Best-effort: tries to find conv/bn/(relu) patterns in BasicBlock/Bottleneck.
    """
    fuse_list: list[list[str]] = [["conv1", "bn1", "relu"]]

    for layer_name in ["layer1", "layer2", "layer3", "layer4"]:
        layer = getattr(model, layer_name, None)
        if layer is None:
            continue
        for block_idx, block in enumerate(layer):
            prefix = f"{layer_name}.{block_idx}"

            # conv1, bn1, relu
            if hasattr(block, "conv1") and hasattr(block, "bn1"):
                names = [f"{prefix}.conv1", f"{prefix}.bn1"]
                # add relu if present
                if hasattr(block, "relu"):
                    names.append(f"{prefix}.relu")
                fuse_list.append(names)

            # conv2, bn2
            if hasattr(block, "conv2") and hasattr(block, "bn2"):
                fuse_list.append([f"{prefix}.conv2", f"{prefix}.bn2"])

            # conv3, bn3 (Bottleneck)
            if hasattr(block, "conv3") and hasattr(block, "bn3"):
                names = [f"{prefix}.conv3", f"{prefix}.bn3"]
                if hasattr(block, "relu"):
                    names.append(f"{prefix}.relu")
                fuse_list.append(names)

    return fuse_list


def get_fuse_list_mobilenetv3(model: nn.Module) -> list[list[str]]:
    """
    MobileNetV3 fusing is model-specific; returning empty list by default.
    If you have a custom MobileNet, provide a fuse_fn to prepare_qat.
    """
    return []


# -----------------------
# QAT utilities
# -----------------------
def prepare_qat(
    model: nn.Module,
    backend: str = "fbgemm",
    fuse_fn: Callable[[nn.Module], list[list[str]]] | None = None,
    inplace: bool = True,
) -> nn.Module:
    """
    Prepare a model for Quantization-Aware Training (QAT).
    - fuse_fn: optional function(model) -> list of lists to fuse
    - backend: 'fbgemm' or 'qnnpack'
    Returns the prepared model (possibly modified in-place).
    """
    torch.backends.quantized.engine = backend
    model.train()

    # Fuse modules if a fuse_fn is provided
    if fuse_fn is not None:
        fuse_list = fuse_fn(model)
        if fuse_list:
            try:
                tq.fuse_modules(model, fuse_list, inplace=inplace)
            except Exception as e:
                # Best-effort: log and continue
                print(
                    f"[QAT] fuse_modules warning: {e}; continuing without those fusions."
                )

    # Select default qconfig for backend
    qconfig = tq.get_default_qat_qconfig(backend)
    model.qconfig = qconfig

    # Prepare QAT in-place
    tq.prepare_qat(model, inplace=inplace)
    return model


def convert_qat(model: nn.Module, inplace: bool = False) -> nn.Module:
    """
    Convert a QAT-prepared/trained model to a quantized model for inference.
    """
    model.eval()
    quantized = tq.convert(model, inplace=inplace)
    return quantized


# -----------------------
# PTQ (Post-training quantization)
# -----------------------
def quantize_dynamic(
    model: nn.Module, dtype=torch.qint8, inplace: bool = False
) -> nn.Module:
    """
    Apply dynamic quantization (fast, no calibration). Usually best for Linear/LSTM.
    For Conv-heavy CNNs, prefer static PTQ or QAT.
    """
    quantized = tq.quantize_dynamic(model, {nn.Linear, nn.LSTM}, dtype=dtype)
    return quantized


def prepare_static_ptq(
    model: nn.Module,
    backend: str = "fbgemm",
    fuse_fn: Callable[[nn.Module], list[list[str]]] | None = None,
) -> nn.Module:
    """
    Prepare for static PTQ: fuse modules (optional), set qconfig, and call prepare.
    After this, run calibration then call convert_static_ptq.
    """
    torch.backends.quantized.engine = backend
    model.eval()

    if fuse_fn is not None:
        fuse_list = fuse_fn(model)
        if fuse_list:
            try:
                tq.fuse_modules(model, fuse_list, inplace=True)
            except Exception as e:
                print(f"[PTQ] fuse_modules warning: {e}")

    model.qconfig = tq.get_default_qconfig(backend)
    tq.prepare(model, inplace=True)
    return model


def convert_static_ptq(model: nn.Module, inplace: bool = False) -> nn.Module:
    """
    Convert a statically prepared & calibrated model to quantized form.
    """
    model.eval()
    quantized = tq.convert(model, inplace=inplace)
    return quantized


# -----------------------
# Helper to auto-select fuse function
# -----------------------
def auto_fuse_fn_for_model(
    model: nn.Module,
) -> Callable[[nn.Module], list[list[str]]] | None:
    name = model.__class__.__name__.lower()
    if "resnet" in name:
        return get_fuse_list_resnet_like
    if "mobilenet" in name:
        return get_fuse_list_mobilenetv3
    return None
