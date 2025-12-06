"""
PyTorch Lightning module wrapper for unified training framework
"""

from typing import Any

import torch
import torch.nn as nn
import torch.optim as optim
from pytorch_lightning import LightningModule
from torchmetrics import Accuracy

from .config import TrainingConfig
from .qkd import QKD


class ModelLightningModule(LightningModule):
    """PyTorch Lightning module wrapper for model training"""

    def __init__(
        self,
        model: nn.Module,
        config: TrainingConfig,
        loss_fn: nn.Module | None = None,
        teacher: nn.Module | None = None,
        t_layer=None,
        s_layer=None,
    ):
        """
        Initialize Lightning module

        Args:
            model: PyTorch model to train
            config: Training configuration
            loss_fn: Custom loss function (optional)
            teacher: Teacher model for knowledge distillation (optional)
        """
        super().__init__()
        self.model = model
        self.config = config
        self.teacher = teacher

        # Save hyperparameters (Lightning best practice - saves config to checkpoint)
        self.save_hyperparameters(ignore=["model", "teacher", "loss_fn"])

        # Setup loss function
        if loss_fn is None:
            self.loss_fn = nn.CrossEntropyLoss()
        else:
            self.loss_fn = loss_fn

        # Freeze teacher model if provided
        if self.teacher is not None:
            self.teacher.eval()
            for param in self.teacher.parameters():
                param.requires_grad = False

        # Initialize metrics (torchmetrics handles device placement automatically)
        self.train_acc = Accuracy(task="multiclass", num_classes=config.num_classes)
        self.val_acc = Accuracy(task="multiclass", num_classes=config.num_classes)
        self.test_acc = Accuracy(task="multiclass", num_classes=config.num_classes)

        self.qkd = QKD(
            config=config,
            teacher_model=teacher,
            student_model=model,
            t_layer=t_layer,
            s_layer=s_layer,
            device=config.device,
        )

    @staticmethod
    def _get_prediction(outputs: torch.Tensor | tuple) -> torch.Tensor:
        """Extract prediction from model outputs"""
        return outputs[0] if isinstance(outputs, tuple) else outputs

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass"""
        return self.model(x)

    def training_step(self, batch, batch_idx):
        imgs, labels = batch
        imgs = imgs.to(self.config.device)
        labels = labels.to(self.config.device)

        loss, loss_dict = self.qkd(imgs, labels)

        # log losses
        self.log("train_loss", loss, on_step=True, on_epoch=True, prog_bar=True)
        for k, v in loss_dict.items():
            self.log(f"train_{k}", v, on_step=True, on_epoch=True)

        # compute student predictions for metrics
        with torch.no_grad():
            logits = self.model(imgs)
            preds = logits.argmax(dim=1)
            self.train_acc.update(preds, labels)
        self.log(
            "train_acc", self.train_acc, on_step=True, on_epoch=True, prog_bar=True
        )
        return loss

    def validation_step(
        self, batch: tuple[torch.Tensor, torch.Tensor], _batch_idx: int
    ) -> None:
        """Validation step"""
        inputs, targets = batch
        inputs = inputs.to(self.config.device)
        targets = targets.to(self.config.device)

        # Forward pass
        outputs = self.model(inputs)
        pred = ModelLightningModule._get_prediction(outputs)
        loss = self.loss_fn(pred, targets)

        # Update and log metrics (Lightning best practice: log only on_epoch for validation)
        preds = pred.argmax(dim=1)
        self.val_acc.update(preds, targets)
        self.log("val_loss", loss, on_step=False, on_epoch=True, prog_bar=True)
        self.log("val_acc", self.val_acc, on_step=False, on_epoch=True, prog_bar=True)

    def configure_optimizers(self) -> dict[str, Any]:
        """Configure optimizer and scheduler (Lightning best practice)"""
        # Collect all parameters (model + QKD projection heads)
        params = list(self.model.parameters())
        if hasattr(self, "qkd"):
            # Add QKD projection head parameters
            if hasattr(self.qkd, "proj_s") and self.qkd.proj_s is not None:
                params.extend(self.qkd.proj_s.parameters())
            if hasattr(self.qkd, "proj_t") and self.qkd.proj_t is not None:
                params.extend(self.qkd.proj_t.parameters())

        # Create optimizer (default to SGD)
        optimizer = optim.SGD(
            params,
            lr=self.config.lr,
            momentum=self.config.momentum,
            weight_decay=self.config.weight_decay,
        )
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=self.config.epochs
        )
        return {"optimizer": optimizer, "lr_scheduler": scheduler}

    def test_step(
        self, batch: tuple[torch.Tensor, torch.Tensor], _batch_idx: int
    ) -> None:
        """Test step"""
        inputs, targets = batch
        inputs = inputs.to(self.config.device)
        targets = targets.to(self.config.device)

        # Forward pass
        outputs = self.model(inputs)
        pred = ModelLightningModule._get_prediction(outputs)
        loss = self.loss_fn(pred, targets)

        # Update and log metrics (Lightning best practice: log only on_epoch for test)
        preds = pred.argmax(dim=1)
        self.test_acc.update(preds, targets)
        self.log("test_loss", loss, on_step=False, on_epoch=True, prog_bar=True)
        self.log("test_acc", self.test_acc, on_step=False, on_epoch=True, prog_bar=True)
