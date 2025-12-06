# Training Guide

## Quick Start

### Basic Training

```python
from new import (
    create_config,
    Trainer,
    prepare_dataloaders,
    set_seed
)
import torch.nn as nn
import torchvision.models as models

# 1. Set seed for reproducibility
set_seed(42)

# 2. Create configuration
config = create_config(
    model="ResNet18",
    num_classes=10,
    data_dir="data/cifar10",
    batch_size=32,
    epochs=50,
    lr=0.01,
    dataset_name="cifar10",
    experiment_name="resnet18_baseline",
)

# 3. Prepare data loaders
train_loader, val_loader, test_loader = prepare_dataloaders(
    path=config.data_dir,
    batch_size=config.batch_size,
    num_workers=config.num_workers,
    val_split=config.val_split,
    test_split=config.test_split,
    augment_transform=aug_transform,  # from new.dataset import aug_transform
)

# 4. Create model
model = models.resnet18(pretrained=False)
model.fc = nn.Linear(model.fc.in_features, config.num_classes)

# 5. Create trainer and train
trainer = Trainer(
    config=config,
    model=model,
    train_loader=train_loader,
    val_loader=val_loader,
)

# 6. Train
results = trainer.train()
print(f"Best validation accuracy: {results['best_val_accuracy']:.4f}")

# 7. Test
if test_loader is not None:
    test_results = trainer.test(test_loader)
```

### Training with Knowledge Distillation

```python
# Load teacher model
teacher = models.resnet50(pretrained=False)
teacher.fc = nn.Linear(teacher.fc.in_features, 10)
# Load checkpoint if needed
# from new.utils import load_model
# load_model("checkpoints/cifar10/teachers/ResNet50_best.pth", teacher)

# Create student model
student = models.resnet18(pretrained=False)
student.fc = nn.Linear(student.fc.in_features, 10)

# Create trainer with teacher
trainer = Trainer(
    config=config,
    model=student,
    train_loader=train_loader,
    val_loader=val_loader,
    teacher_model=teacher,  # Add teacher for KD
)

# Train
results = trainer.train()
```

## Architecture: Why Separate Lightning Module and Trainer?

### **ModelLightningModule** (`lightning_module.py`)
- **Purpose**: Defines the **model logic** (training/validation/test steps)
- **What it does**:
  - Implements `training_step()`, `validation_step()`, `test_step()`
  - Defines optimizer and scheduler in `configure_optimizers()`
  - Handles metrics (accuracy, loss)
  - This is the **Lightning module** - required by PyTorch Lightning

### **Trainer** (`trainer.py`)
- **Purpose**: Convenience wrapper that **sets up Lightning infrastructure**
- **What it does**:
  - Creates Lightning's `Trainer` object with callbacks and loggers
  - Sets up `ModelCheckpoint` callback (saves best model)
  - Sets up `CSVLogger` (logs metrics to CSV)
  - Provides simple `train()` and `test()` methods
  - Saves metadata JSON file

### Why This Separation?

1. **Lightning Requirement**: Lightning requires a `LightningModule` class - this is `ModelLightningModule`
2. **Convenience**: The `Trainer` wrapper simplifies setup (callbacks, loggers, paths)
3. **Reusability**: You can use `ModelLightningModule` directly with Lightning's `Trainer` if you prefer

### Alternative: Use Lightning Directly

If you prefer to use Lightning directly without the wrapper:

```python
from pytorch_lightning import Trainer as LightningTrainer
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.loggers import CSVLogger
from new.lightning_module import ModelLightningModule

# Create Lightning module
lightning_module = ModelLightningModule(
    model=model,
    config=config,
    teacher_model=teacher,  # optional
)

# Setup callbacks and loggers
checkpoint_callback = ModelCheckpoint(
    dirpath="checkpoints/cifar10",
    filename="best",
    monitor="val_acc",
    mode="max",
)

csv_logger = CSVLogger(save_dir="logs/cifar10", name="experiment")

# Create Lightning trainer
trainer = LightningTrainer(
    max_epochs=50,
    accelerator="gpu",
    devices=1,
    callbacks=[checkpoint_callback],
    logger=[csv_logger],
)

# Train
trainer.fit(lightning_module, train_loader, val_loader)

# Test
trainer.test(lightning_module, test_loader)
```

The `Trainer` wrapper just automates this setup for you!

## Training Output

After training, you'll find:

1. **Checkpoint**: `checkpoints/{dataset}/{experiment_name}/{experiment_name}_best.ckpt`
2. **Logs**: `logs/{dataset}/{experiment_name}/version_X/metrics.csv`
3. **Metadata**: `checkpoints/{dataset}/{experiment_name}/{experiment_name}_metadata.json`

## Configuration Options

See `config.py` for all available options:
- Model: `ResNet18`, `ResNet50`, etc.
- Optimizer: `SGD`, `Adam`, `AdamW`
- Scheduler: `StepLR`, `CosineAnnealingLR`, `ReduceLROnPlateau`
- Precision: `32`, `16`, `bf16`
- Gradient accumulation, clipping, etc.

