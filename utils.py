"""
Common utilities for the unified training framework
"""

import random
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.quantization as tq


class ProjectionHead(nn.Module):
    """
    Lightweight projection head for contrastive KD.
    Maps activation maps -> embedding vector (B, D)
    """

    def __init__(self, in_channels, proj_dim=128):
        super().__init__()

        # Bottleneck reduces computation + improves representation
        hidden = max(in_channels // 2, proj_dim)

        self.net = nn.Sequential(
            nn.Conv2d(in_channels, hidden, kernel_size=1, bias=False),
            nn.BatchNorm2d(hidden),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, proj_dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(proj_dim),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),  # -> (B, D, 1, 1)
        )

    def forward(self, x):
        x = self.net(x)
        return x.squeeze(-1).squeeze(-1)  # -> (B, D)


class MemoryQueue:
    """
    Queue storing teacher embeddings for contrastive negative sampling.
    - First-in-first-out
    - Stores (capacity x dim) tensor
    - Works on GPU
    """

    def __init__(self, dim, capacity=4096, device="cuda"):
        self.capacity = capacity
        self.dim = dim
        self.device = device

        self.queue = torch.zeros((capacity, dim), device=device)
        self.ptr = 0
        self.full = False

    def enqueue(self, feats):
        """
        feats: (B, dim)
        """
        B = feats.size(0)
        if self.capacity <= B:
            self.queue[:] = feats[-self.capacity :]
            self.ptr = 0
            self.full = True
            return

        # Insert sequentially
        end = self.ptr + B
        if end <= self.capacity:
            self.queue[self.ptr : end] = feats
        else:
            first = self.capacity - self.ptr
            self.queue[self.ptr :] = feats[:first]
            self.queue[: B - first] = feats[first:]

        self.ptr = (self.ptr + B) % self.capacity
        if self.ptr == 0:
            self.full = True

    def sample(self, K=None):
        """
        Returns negative samples.
        If K is None -> return full queue (or filled part)
        """
        negatives = self.queue[: self.ptr] if not self.full else self.queue

        if K is None or negatives.size(0) <= K:
            return negatives

        # Random subset of negatives
        idx = torch.randint(0, negatives.size(0), (K,), device=self.device)
        return negatives[idx]


def prepare_qat(model: torch.nn.Module, backend: str = "fbgemm"):
    """
    Prepare model for QAT. Caller must ensure modules are fusable (Conv+BN+ReLU).
    """
    torch.backends.quantized.engine = backend
    model.train()
    # Set a default qconfig; for CPU fbgemm or qnnpack
    model.qconfig = tq.get_default_qat_qconfig(backend)
    # fuse modules if possible - user should override for specific model
    # e.g., tq.fuse_modules(model, [['conv','bn','relu']])
    # generic prepare
    tq.prepare_qat(model, inplace=True)
    return model


def convert_qat(model: torch.nn.Module):
    """
    Convert a prepared QAT model to quantized version (post-training conversion).
    """
    model.eval()
    quantized = tq.convert(model.eval(), inplace=False)
    return quantized


def count_parameters(model: nn.Module) -> tuple[int, int]:
    """
    Count model parameters

    Args:
        model: PyTorch model

    Returns:
        Tuple of (total_params, trainable_params)
    """
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total_params, trainable_params


def load_model(
    checkpoint_path: str, model: nn.Module, device: str = "cpu"
) -> dict[str, Any]:
    """
    Load model from checkpoint (Lightning format)

    Args:
        checkpoint_path: Path to Lightning checkpoint file
        model: Model to load state into
        device: Device to load on

    Returns:
        Dictionary with checkpoint information
    """
    # Lightning checkpoints contain 'state_dict' key
    checkpoint = torch.load(checkpoint_path, map_location=device)

    # Handle both Lightning format and custom format
    if "state_dict" in checkpoint:
        # Lightning checkpoint format
        state_dict = checkpoint["state_dict"]
        # Remove 'model.' prefix if present (Lightning wraps model)
        model_state_dict = {
            k.replace("model.", ""): v
            for k, v in state_dict.items()
            if k.startswith("model.")
        }
        if model_state_dict:
            model.load_state_dict(model_state_dict, strict=False)
        else:
            # Try loading directly
            model.load_state_dict(state_dict, strict=False)
    elif "model_state_dict" in checkpoint:
        # Custom format
        model.load_state_dict(checkpoint["model_state_dict"])
    else:
        # Assume entire checkpoint is state_dict
        model.load_state_dict(checkpoint, strict=False)

    return checkpoint


def set_seed(seed: int = 42) -> None:
    """
    Set random seed for reproducibility

    Args:
        seed: Random seed
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_layer_by_name(model: nn.Module, layer_name: str) -> nn.Module | None:
    """
    Get a layer from model by name (e.g., 'layer3', 'layer4', 'features.10')

    Args:
        model: PyTorch model
        layer_name: Name of the layer (supports nested names with dots)

    Returns:
        The layer module or None if not found
    """
    try:
        parts = layer_name.split(".")
        layer = model
        for part in parts:
            layer = getattr(layer, part)
        return layer
    except AttributeError:
        return None


def find_intermediate_layer(
    model: nn.Module, target_layer: str | None = None
) -> nn.Module | None:
    """
    Find an intermediate layer for activation hooks.
    For ResNet: defaults to layer3 (or layer4 if layer3 not found)
    For other models: tries common patterns or uses target_layer

    Args:
        model: PyTorch model
        target_layer: Optional specific layer name (e.g., 'layer3', 'features.10')

    Returns:
        The layer module or None
    """
    if target_layer:
        return get_layer_by_name(model, target_layer)

    # Auto-detect for common architectures
    model_name = model.__class__.__name__.lower()

    # ResNet family
    if "resnet" in model_name:
        # Try layer3 first (common for KD), fallback to layer4
        layer = get_layer_by_name(model, "layer3")
        if layer is None:
            layer = get_layer_by_name(model, "layer4")
        return layer

    # MobileNet
    if "mobilenet" in model_name:
        # Try to find a mid-level feature layer
        if hasattr(model, "features"):
            features = model.features
            # Get a layer around 2/3 through the features
            num_layers = len(list(features))
            target_idx = int(num_layers * 0.67)
            for i, module in enumerate(features):
                if i == target_idx:
                    return module
        return None

    # VGG
    if "vgg" in model_name:
        if hasattr(model, "features"):
            features = model.features
            num_layers = len(list(features))
            target_idx = int(num_layers * 0.67)
            for i, module in enumerate(features):
                if i == target_idx:
                    return module
        return None

    # Default: try to find any conv layer in the model
    for name, module in model.named_modules():
        if isinstance(module, (nn.Conv2d, nn.BatchNorm2d)):
            # Return the first significant conv layer we find
            if "layer" in name or "block" in name or "features" in name:
                return module

    return None
