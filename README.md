# Unified Training and Testing Framework

A comprehensive, modular framework for training and testing deep learning models with support for knowledge distillation.

## Components

### 1. **config.py** - Configuration Management
- `TrainingConfig`: Dataclass-based configuration with validation
- Supports all training hyperparameters
- Save/load configurations as JSON
- Automatic experiment naming

### 2. **trainer.py** - Training Framework
- `Trainer`: Unified trainer class using PyTorch Lightning
- **PyTorch Lightning features**:
  - Mixed precision training (FP16, BF16)
  - Gradient accumulation
  - Automatic device management (1 GPU)
  - Built-in checkpointing and logging
- Supports custom loss functions
- Knowledge distillation support (teacher model)
- Automatic best model checkpointing

### 3. **lightning_module.py** - Lightning Module
- `ModelLightningModule`: PyTorch Lightning module wrapper
- Handles training/validation/test steps
- Automatic optimizer and scheduler configuration
- Built-in metrics using torchmetrics (Accuracy)
- Automatic metric aggregation and logging

### 4. **utils.py** - Common Utilities
- Device management
- Model creation (ResNet18, ResNet50, ResNet32, MultiBranchNet)
- Optimizer creation (SGD, Adam, AdamW)
- Scheduler creation (StepLR, CosineAnnealingLR, ReduceLROnPlateau)
- Parameter counting
- Random seed setting

### 5. **dataset.py** - Data Loading
- `prepare_dataloaders`: Create train/val/test loaders
- Support for data augmentation
- Automatic train/val/test splitting

## Usage Example

```python
from new import (
    TrainingConfig,
    create_config,
    Trainer,
    prepare_dataloaders,
    set_seed
)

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
    dataset_name="cifar10"
)

# 3. Prepare data
train_loader, val_loader, test_loader = prepare_dataloaders(
    path=config.data_dir,
    batch_size=config.batch_size,
    augment_transform=None if not config.augment else aug_transform
)

# 4. Create model directly
import torch.nn as nn
import torchvision.models as models

if config.model == "ResNet18":
    model = models.resnet18(pretrained=False)
    model.fc = nn.Linear(model.fc.in_features, config.num_classes)
elif config.model == "ResNet50":
    model = models.resnet50(pretrained=False)
    model.fc = nn.Linear(model.fc.in_features, config.num_classes)

# 5. Create trainer
trainer = Trainer(
    config=config,
    model=model,
    train_loader=train_loader,
    val_loader=val_loader
)

# 6. Train
results = trainer.train()

# 7. Evaluate using Lightning's built-in test()
if test_loader is not None:
    test_results = trainer.test(test_loader)
    # Results are automatically printed by trainer.test()
```

### Using PyTorch Lightning

```python
# Lightning is used by default
config = create_config(
    model="ResNet18",
    num_classes=10,
    data_dir="data/cifar10",
    batch_size=32,
    epochs=50,
    lr=0.01,
    precision="16",  # Use FP16 mixed precision
    accumulate_grad_batches=4,  # Gradient accumulation
    dataset_name="cifar10"
)

# Training uses Lightning automatically
trainer = Trainer(config=config, model=model, train_loader=train_loader, 
                  val_loader=val_loader)
results = trainer.train()

# Test using Lightning's built-in test()
test_results = trainer.test(test_loader)
```

**Lightning Features:**
- **Mixed Precision**: Set `precision="16"` or `"bf16"` for faster training
- **Gradient Accumulation**: Use `accumulate_grad_batches` to simulate larger batch sizes
- **Automatic Device Management**: Uses 1 GPU if available, falls back to CPU
- **Built-in Checkpointing**: Automatic best model saving
- **CSV Logging**: Automatic CSV logs for metrics

## Knowledge Distillation Example

```python
# Load teacher model
import torch.nn as nn
import torchvision.models as models

teacher_model = models.resnet50(pretrained=False)
teacher_model.fc = nn.Linear(teacher_model.fc.in_features, 10)
# Load checkpoint if needed
# from new.utils import load_model
# load_model("checkpoints/teacher_best.pth", teacher_model)

# Create trainer with teacher
trainer = Trainer(
    config=config,
    model=student_model,
    train_loader=train_loader,
    val_loader=val_loader,
    teacher_model=teacher_model  # Add teacher for KD
)

# Train with knowledge distillation
results = trainer.train()
```

## Features

- ✅ **PyTorch Lightning Integration**: Full Lightning support for training, validation, and testing
- ✅ **Modular Design**: Each component is independent and reusable
- ✅ **Type Hints**: Full type annotations for better IDE support
- ✅ **Automatic Logging**: Lightning's CSV logger tracks all metrics automatically
- ✅ **Checkpoint Management**: Lightning's built-in checkpointing with best model saving
- ✅ **Metrics Tracking**: Built-in torchmetrics for accuracy and other metrics
- ✅ **Flexible Configuration**: Easy to extend and customize
- ✅ **Knowledge Distillation**: Built-in support for teacher-student training
- ✅ **Mixed Precision**: Support for FP16/BF16 training
- ✅ **Gradient Accumulation**: Simulate larger batch sizes

## Directory Structure

```
new/
├── __init__.py          # Package exports
├── config.py            # Configuration management
├── trainer.py           # Training framework (uses Lightning)
├── lightning_module.py  # Lightning module wrapper
├── utils.py             # Common utilities
├── dataset.py           # Data loading
├── example_usage.py     # Example usage script
└── README.md            # This file
```

## Next Steps

To extend the framework for specific knowledge distillation methods:

1. **Create custom loss functions** in your KD method file
2. **Pass custom loss to Trainer** via `loss_fn` parameter
3. **Use Lightning's built-in features** for metrics, logging, and checkpointing

Example:
```python
def custom_kd_loss(pred, targets, teacher_pred):
    # Custom knowledge distillation loss
    return kd_loss(pred, targets, teacher_pred)

trainer = Trainer(
    config=config,
    model=model,
    train_loader=train_loader,
    val_loader=val_loader,
    loss_fn=custom_kd_loss,
    teacher_model=teacher_model
)
```

