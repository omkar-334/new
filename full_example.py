"""
Full example script for training with QAT + QKD (Quantization-Aware Training + Quantized Knowledge Distillation)

This script demonstrates:
1. Training a teacher model
2. Training a student with QKD (Quantized Knowledge Distillation)
3. Optional QAT (Quantization-Aware Training) integration
4. Model quantization and evaluation

Supports any pluggable PyTorch model architecture.
"""

import os
import sys
from dataclasses import replace
from pathlib import Path

import torch
import torch.nn as nn
import torchvision.models as models

# Add parent directory to path if needed
sys.path.insert(0, str(Path(__file__).parent.parent))

from new.config import TrainingConfig, create_config
from new.dataset import aug_transform, prepare_dataloaders
from new.trainer import Trainer
from new.utils import find_intermediate_layer, load_model, set_seed


def create_model(
    model_name: str, num_classes: int, pretrained: bool = False
) -> nn.Module:
    """
    Create a model by name (pluggable architecture support)

    Args:
        model_name: Model name (e.g., 'ResNet18', 'ResNet50', 'MobileNetV3')
        num_classes: Number of output classes
        pretrained: Whether to use pretrained weights

    Returns:
        PyTorch model
    """
    model_map = {
        "ResNet18": models.resnet18,
        "ResNet34": models.resnet34,
        "ResNet50": models.resnet50,
        "ResNet101": models.resnet101,
        "MobileNetV3": models.mobilenet_v3_small,
    }

    if model_name not in model_map:
        raise ValueError(
            f"Unknown model: {model_name}. Available: {list(model_map.keys())}"
        )

    model_fn = model_map[model_name]
    model = model_fn(pretrained=pretrained)

    # Modify final layer for num_classes
    if "resnet" in model_name.lower():
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif "mobilenet" in model_name.lower():
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_classes)

    return model


def train_teacher(
    config: TrainingConfig,
    train_loader,
    val_loader,
    test_loader=None,
) -> tuple[nn.Module, dict]:
    """
    Train a teacher model (standard training, no KD)

    Returns:
        Trained teacher model and training results
    """
    print("=" * 80)
    print("TRAINING TEACHER MODEL")
    print("=" * 80)

    # Create teacher model
    teacher = create_model(config.model, config.num_classes, pretrained=False)
    print(f"Created teacher: {config.model}")

    # Use same config, just override experiment name for logging
    # KD flags don't matter since teacher=None means no KD will run
    train_config = replace(config, experiment_name=f"{config.model}_teacher")

    # Train teacher
    trainer = Trainer(
        config=train_config,
        model=teacher,
        train_loader=train_loader,
        val_loader=val_loader,
        teacher=None,  # No teacher = no KD, regardless of config flags
    )

    results = trainer.train()

    # Test teacher
    if test_loader is not None:
        test_results = trainer.test(test_loader)
        print(f"Teacher test accuracy: {test_results[0].get('test_acc', 0):.4f}")

    # Load best checkpoint
    if results["checkpoint_path"]:
        load_model(results["checkpoint_path"], teacher, device=config.device)
        print(f"Loaded best teacher from: {results['checkpoint_path']}")

    return teacher, results


def train_student_with_qkd(
    config: TrainingConfig,
    teacher: nn.Module,
    train_loader,
    val_loader,
    test_loader=None,
    student_model_name: str = "ResNet18",
) -> tuple[nn.Module, dict]:
    """
    Train a student model with QKD (Quantized Knowledge Distillation)

    Args:
        config: Training configuration
        teacher: Pre-trained teacher model
        train_loader: Training data loader
        val_loader: Validation data loader
        test_loader: Test data loader (optional)
        student_model_name: Name of student model architecture

    Returns:
        Trained student model and training results
    """
    print("=" * 80)
    print("TRAINING STUDENT WITH QKD")
    print("=" * 80)

    # Create student model (typically smaller than teacher)
    student = create_model(student_model_name, config.num_classes, pretrained=False)
    print(f"Created student: {student_model_name}")

    # Find layers for activation hooks (auto-detect)
    s_layer = find_intermediate_layer(student)
    t_layer = find_intermediate_layer(teacher)

    if s_layer is None:
        raise ValueError(
            f"Could not auto-detect student layer for {student_model_name}"
        )
    if t_layer is None:
        raise ValueError("Could not auto-detect teacher layer")

    print(f"Student hook layer: {s_layer}")
    print(f"Teacher hook layer: {t_layer}")

    # Use same config, just override model name and experiment name
    # KD flags should already be set in base config for student training
    train_config = replace(
        config,
        model=student_model_name,
        experiment_name=f"{student_model_name}_qkd_student",
    )

    # Train student with QKD
    trainer = Trainer(
        config=train_config,
        model=student,
        train_loader=train_loader,
        val_loader=val_loader,
        teacher=teacher,  # Teacher provided = KD will run based on config flags
        t_layer=t_layer,
        s_layer=s_layer,
    )

    results = trainer.train()

    # Test student
    if test_loader is not None:
        test_results = trainer.test(test_loader)
        print(f"Student test accuracy: {test_results[0].get('test_acc', 0):.4f}")

    # Load best checkpoint
    if results["checkpoint_path"]:
        load_model(results["checkpoint_path"], student, device=config.device)
        print(f"Loaded best student from: {results['checkpoint_path']}")

    return student, results


def quantize_model(
    model: nn.Module,
    calibration_loader=None,
    method: str = "qat",
) -> nn.Module:
    """
    Quantize a trained model

    Args:
        model: Trained model
        calibration_loader: Data loader for calibration (for static PTQ)
        method: Quantization method ('qat', 'dynamic', 'static')

    Returns:
        Quantized model
    """
    print("=" * 80)
    print(f"QUANTIZING MODEL ({method.upper()})")
    print("=" * 80)

    model.eval()

    if method == "dynamic":
        from new.qat import quantize_dynamic

        quantized = quantize_dynamic(model, dtype=torch.qint8, inplace=False)
        print("Applied dynamic quantization")

    elif method == "static":
        if calibration_loader is None:
            raise ValueError("calibration_loader required for static PTQ")
        from new.qat import (
            auto_fuse_fn_for_model,
            convert_static_ptq,
            prepare_static_ptq,
        )

        fuse_fn = auto_fuse_fn_for_model(model)
        prepared = prepare_static_ptq(model, backend="fbgemm", fuse_fn=fuse_fn)
        # Calibrate
        with torch.no_grad():
            for i, (imgs, _) in enumerate(calibration_loader):
                imgs = imgs.to(next(model.parameters()).device)
                prepared(imgs)
                if i >= 10:  # Calibrate on 10 batches
                    break
        quantized = convert_static_ptq(prepared, inplace=False)
        print("Applied static PTQ with calibration")

    elif method == "qat":
        # QAT models are already quantized after training
        from new.qat import convert_qat

        quantized = convert_qat(model, inplace=False)
        print("Converted QAT model to quantized")

    else:
        raise ValueError(f"Unknown quantization method: {method}")

    return quantized


def main():
    """Main training pipeline"""
    # ============================================================================
    # 1. Configuration (Single config for the entire experiment)
    # ============================================================================
    set_seed(42)

    # Single experiment config - used for both teacher and student training
    # Only experiment_name and model name are overridden per training run
    config = create_config(
        # Model (teacher architecture - student will be specified separately)
        model="ResNet50",  # Teacher model architecture
        num_classes=10,
        device="cuda" if torch.cuda.is_available() else "cpu",
        # Data
        data_dir="data/cifar10",  # Update this path
        batch_size=32,
        num_workers=4,
        val_split=0.2,
        test_split=0.1,
        augment=True,
        # Training
        epochs=30,
        lr=0.001,
        momentum=0.9,
        weight_decay=5e-4,
        # QKD settings (for student training - ignored when teacher=None)
        use_kd=True,
        temperature=4.0,
        lambda_cls=1.0,
        lambda_kd=0.5,
        use_act=True,
        lambda_act=0.5,
        use_contrast=True,
        lambda_contrast=0.5,
        proj_dim=128,
        memory_size=4096,
        use_causal=True,
        lambda_causal=0.2,
        # Quantization
        use_quant=False,  # Set to True for quantization regularization during training
        lambda_quant=0.01,
        enable_qat=False,  # Set to True to prepare model for QAT
        # Logging
        dataset_name="cifar10",
        experiment_name=None,  # Auto-generated per training run
    )

    # ============================================================================
    # 2. Prepare Data
    # ============================================================================
    print("=" * 80)
    print("PREPARING DATA")
    print("=" * 80)

    if not os.path.exists(config.data_dir):
        raise FileNotFoundError(
            f"Data directory not found: {config.data_dir}\n"
            "Please update 'data_dir' in config to point to your dataset."
        )

    train_loader, val_loader, test_loader = prepare_dataloaders(
        path=config.data_dir,
        batch_size=config.batch_size,
        num_workers=config.num_workers,
        val_split=config.val_split,
        test_split=config.test_split,
        augment_transform=aug_transform if config.augment else None,
    )

    print(f"Train batches: {len(train_loader)}")
    print(f"Val batches: {len(val_loader)}")
    if test_loader:
        print(f"Test batches: {len(test_loader)}")

    # ============================================================================
    # 3. Train Teacher (Optional - skip if you have a pre-trained teacher)
    # ============================================================================
    teacher_path = None  # Set to checkpoint path if you have a pre-trained teacher

    if teacher_path and os.path.exists(teacher_path):
        print("=" * 80)
        print("LOADING PRE-TRAINED TEACHER")
        print("=" * 80)
        teacher = create_model(config.model, config.num_classes, pretrained=False)
        load_model(teacher_path, teacher, device=config.device)
        teacher.eval()
        print(f"Loaded teacher from: {teacher_path}")
    else:
        # Train teacher from scratch
        teacher, teacher_results = train_teacher(
            config=config,
            train_loader=train_loader,
            val_loader=val_loader,
            test_loader=test_loader,
        )
        teacher_path = teacher_results.get("checkpoint_path")

    # ============================================================================
    # 4. Train Student with QKD
    # ============================================================================
    student, student_results = train_student_with_qkd(
        config=config,
        teacher=teacher,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        student_model_name="ResNet18",  # Smaller student
    )

    # ============================================================================
    # 5. Optional: Quantize Student Model
    # ============================================================================
    if config.enable_qat:
        # QAT model is already quantized-ready
        quantized_student = quantize_model(student, method="qat")
        print("Student model is QAT-ready and can be converted to quantized format")
    else:
        # Post-training quantization
        print("\n" + "=" * 80)
        print("OPTIONAL: Post-Training Quantization")
        print("=" * 80)
        print("To quantize the student model, uncomment the following:")
        print(
            "# quantized_student = quantize_model(student, calibration_loader=val_loader, method='static')"
        )

    # ============================================================================
    # 6. Summary
    # ============================================================================
    print("\n" + "=" * 80)
    print("TRAINING COMPLETE")
    print("=" * 80)
    print(f"Teacher checkpoint: {teacher_path}")
    print(f"Student checkpoint: {student_results.get('checkpoint_path')}")
    print(f"Teacher val accuracy: {teacher_results.get('best_val_accuracy', 0):.4f}")
    print(f"Student val accuracy: {student_results.get('best_val_accuracy', 0):.4f}")
    print("=" * 80)


if __name__ == "__main__":
    main()
