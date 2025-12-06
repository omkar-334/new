"""
Unified trainer for training models using PyTorch Lightning
"""

import json
from pathlib import Path
from typing import Any, Callable

import torch
import torch.nn as nn
from pytorch_lightning import Trainer as LightningTrainer
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.loggers import CSVLogger
from torch.utils.data import DataLoader

from .config import TrainingConfig
from .lightning_module import ModelLightningModule


class Trainer:
    """Unified trainer for model training using PyTorch Lightning"""

    def __init__(
        self,
        config: TrainingConfig,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        loss_fn: Callable | None = None,
        teacher: nn.Module | None = None,
        t_layer: nn.Module | None = None,
        s_layer: nn.Module | None = None,
    ):
        """
        Initialize trainer

        Args:
            config: Training configuration
            model: Model to train (student)
            train_loader: Training data loader
            val_loader: Validation data loader
            loss_fn: Custom loss function (optional)
            teacher: Teacher model for knowledge distillation (optional)
            t_layer: Teacher layer for activation hooks (optional, auto-detected if None)
            s_layer: Student layer for activation hooks (optional, auto-detected if None)
        """
        self.config = config
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.teacher = teacher

        # Auto-detect layers if not provided
        from .utils import find_intermediate_layer

        if s_layer is None:
            s_layer = find_intermediate_layer(model)
            if s_layer is None:
                raise ValueError(
                    "Could not auto-detect student layer. Please provide s_layer explicitly."
                )

        if teacher is not None and t_layer is None:
            t_layer = find_intermediate_layer(teacher)
            if t_layer is None:
                print(
                    "Warning: Could not auto-detect teacher layer. QKD may not work properly."
                )

        # Prepare QAT if enabled
        if config.enable_qat:
            from .qat import auto_fuse_fn_for_model, prepare_qat

            fuse_fn = auto_fuse_fn_for_model(model)
            model = prepare_qat(model, backend="fbgemm", fuse_fn=fuse_fn, inplace=True)
            self.model = model

        # Setup Lightning module
        self.lightning_module = ModelLightningModule(
            model=model,
            config=config,
            loss_fn=loss_fn,
            teacher=teacher,
            t_layer=t_layer,
            s_layer=s_layer,
        )

        # Setup checkpoint callback (Lightning best practice)
        self.checkpoint_callback = ModelCheckpoint(
            dirpath=self.config.get_save_path(),
            filename=f"{self.config.experiment_name}_best",
            monitor="val_acc",
            mode="max",
            save_top_k=1,
            save_last=False,
        )

        # Setup CSV logger for Lightning
        csv_logger = CSVLogger(
            save_dir=self.config.get_log_path(),
            name=self.config.experiment_name,
        )

        # Create Lightning trainer (always use 1 GPU)
        self.lightning_trainer = LightningTrainer(
            max_epochs=self.config.epochs,
            accelerator="gpu" if torch.cuda.is_available() else "cpu",
            devices=1,
            precision=self.config.precision,
            gradient_clip_val=self.config.gradient_clip_val
            if self.config.gradient_clip_val > 0
            else None,
            accumulate_grad_batches=self.config.accumulate_grad_batches,
            enable_progress_bar=self.config.enable_progress_bar,
            enable_model_summary=self.config.enable_model_summary,
            log_every_n_steps=self.config.log_every_n_steps,
            callbacks=[self.checkpoint_callback],
            logger=[csv_logger],
            resume_from_checkpoint=self.config.resume,
        )

    def train(self) -> dict[str, Any]:
        """Training using PyTorch Lightning"""
        print("=" * 80)
        print("Starting Training")
        print("=" * 80)
        # Lightning will show model summary if enable_model_summary=True

        # Train with Lightning
        self.lightning_trainer.fit(
            self.lightning_module,
            train_dataloaders=self.train_loader,
            val_dataloaders=self.val_loader,
        )

        # Get best metrics and checkpoint path from Lightning callback (best practice)
        checkpoint_path = self.checkpoint_callback.best_model_path or None

        # Get best validation accuracy from callback
        best_val_acc = 0.0
        if (
            hasattr(self.checkpoint_callback, "best_model_score")
            and self.checkpoint_callback.best_model_score is not None
        ):
            score = self.checkpoint_callback.best_model_score
            best_val_acc = (
                score.item() if isinstance(score, torch.Tensor) else float(score)
            )

        # Save training metadata (Lightning tracks full history in CSV logs)
        metadata = {
            "best_val_accuracy": best_val_acc,
            "total_epochs": self.config.epochs,
            "checkpoint_path": checkpoint_path,
        }
        metadata_path = (
            Path(self.config.get_save_path())
            / f"{self.config.experiment_name}_metadata.json"
        )
        metadata_path.parent.mkdir(parents=True, exist_ok=True)
        with open(metadata_path, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2)

        print("=" * 80)
        print(f"Training completed! Best validation accuracy: {best_val_acc:.4f}")
        print(f"Checkpoint saved: {checkpoint_path}")
        print("=" * 80)

        return {
            "best_val_accuracy": best_val_acc,
            "checkpoint_path": checkpoint_path,
        }

    def test(self, test_loader: DataLoader) -> list[dict[str, Any]]:
        """
        Test model using PyTorch Lightning

        Args:
            test_loader: Test data loader

        Returns:
            List of dictionaries with test metrics (Lightning format)
        """
        print("=" * 80)
        print("Starting Test Evaluation")
        print("=" * 80)

        test_results = self.lightning_trainer.test(
            self.lightning_module,
            dataloaders=test_loader,
            verbose=True,
        )

        # Print results
        if test_results and len(test_results) > 0:
            metrics = test_results[0]
            print("=" * 80)
            print("Test Results:")
            if "test_loss" in metrics:
                loss = metrics["test_loss"]
                if hasattr(loss, "item"):
                    loss = loss.item()
                print(f"  Test Loss: {loss:.4f}")
            if "test_acc" in metrics:
                acc = metrics["test_acc"]
                if hasattr(acc, "item"):
                    acc = acc.item() * 100.0
                print(f"  Test Accuracy: {acc:.2f}%")
            print("=" * 80)

        return test_results
