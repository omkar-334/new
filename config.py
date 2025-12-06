"""
Unified configuration for QKD + standard training
"""

import json
import os
from dataclasses import asdict, dataclass
from typing import Any


@dataclass
class TrainingConfig:
    """Unified training configuration with full QKD support"""

    # ---------------------------
    # Model configuration
    # ---------------------------
    model: str = "ResNet18"
    num_classes: int = 10
    device: str = "cuda"

    # ---------------------------
    # Data configuration
    # ---------------------------
    data_dir: str = "data"
    batch_size: int = 32
    num_workers: int = 4
    val_split: float = 0.2
    test_split: float = 0.1
    augment: bool = True
    seed: int = 42

    # ---------------------------
    # Standard training configuration
    # ---------------------------
    epochs: int = 30
    lr: float = 0.001
    momentum: float = 0.9
    weight_decay: float = 5e-4
    step_size: int = 10
    gamma: float = 0.1

    # ---------------------------
    # Core KD configuration (old)
    # ---------------------------
    use_kd: bool = False  # Enable KD
    teacher_path: str | None = None
    temperature: float = 4.0
    alpha: float = 0.1  # KD loss weight
    beta: float = 0.0  # FitNets or AT support (legacy)

    # ---------------------------
    # QKD / CCAD advanced configuration
    # ---------------------------

    # CE weighting
    lambda_cls: float = 1.0

    # Logit KD
    lambda_kd: float = 0.5  # replaces alpha in QKD setup

    # Activation alignment
    use_act: bool = True
    lambda_act: float = 0.5

    # Contrastive alignment
    use_contrast: bool = True
    lambda_contrast: float = 0.5
    proj_dim: int = 128
    memory_size: int = 4096

    # Causal / GradCAM alignment
    use_causal: bool = True
    lambda_causal: float = 0.2

    # Quantization-aware regularization
    use_quant: bool = False
    lambda_quant: float = 0.01
    enable_qat: bool = False  # If True, prepare model for QAT

    # ---------------------------
    # Precomputation options
    # ---------------------------
    precompute_teacher_activations: bool = False
    precompute_teacher_saliency: bool = False
    precompute_dir: str = "./precomputed"

    # ---------------------------
    # PyTorch Lightning settings
    # ---------------------------
    precision: str = "32"
    gradient_clip_val: float = 0.0
    accumulate_grad_batches: int = 1
    enable_progress_bar: bool = True
    enable_model_summary: bool = True
    log_every_n_steps: int = 100

    # ---------------------------
    # Logging / saving
    # ---------------------------
    save_dir: str = "checkpoints"
    log_dir: str = "logs"
    experiment_name: str | None = None
    dataset_name: str = "default"

    # Resume training
    resume: str | None = None

    # ---------------------------
    # System initialization
    # ---------------------------
    def __post_init__(self):
        """Create default experiment name if not provided"""
        if self.experiment_name is None:
            from datetime import datetime

            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            self.experiment_name = f"{self.model}_{timestamp}"

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary"""
        return asdict(self)

    def save(self, path: str):
        """Save configuration to JSON"""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, path: str) -> "TrainingConfig":
        """Load configuration from JSON"""
        with open(path, encoding="utf-8") as f:
            cfg = json.load(f)
        return cls.from_dict(cfg)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "TrainingConfig":
        """Construct config from dictionary"""
        return cls(**d)

    def get_save_path(self) -> str:
        """Directory for checkpoints"""
        return os.path.join(self.save_dir, self.dataset_name, self.experiment_name)

    def get_log_path(self) -> str:
        """Directory for logs"""
        return os.path.join(self.log_dir, self.dataset_name, self.experiment_name)


def create_config(**kwargs) -> TrainingConfig:
    """Convenience constructor"""
    return TrainingConfig(**kwargs)
