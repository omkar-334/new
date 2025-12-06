"""
Example usage of the unified training and testing framework
"""

import torch.nn as nn
import torchvision.models as models

from .config import create_config
from .dataset import aug_transform, prepare_dataloaders
from .trainer import Trainer
from .utils import set_seed


def main():
    """Example training and evaluation pipeline"""
    # Set random seed for reproducibility
    set_seed(42)

    # 1. Create configuration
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

    # Validate configuration
    config.validate()

    # 2. Prepare data loaders
    print("Preparing data loaders...")
    train_loader, val_loader, test_loader = prepare_dataloaders(
        path=config.data_dir,
        batch_size=config.batch_size,
        num_workers=config.num_workers,
        val_split=config.val_split,
        test_split=config.test_split,
        augment_transform=None if not config.augment else aug_transform,
    )

    # 3. Create model directly
    print(f"Creating {config.model} model...")
    model = models.resnet18(pretrained=False)
    model.fc = nn.Linear(model.fc.in_features, config.num_classes)

    # 4. Create trainer
    trainer = Trainer(
        config=config,
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
    )

    # 6. Train model
    print("\nStarting training...")
    training_results = trainer.train()

    print("\nTraining completed!")
    print(f"Best validation accuracy: {training_results['best_val_accuracy']:.4f}")

    # 7. Evaluate on test set using Lightning
    test_results = None
    if test_loader is not None:
        print("\nEvaluating on test set...")
        test_results = trainer.test(test_loader)
        # Results are already printed by trainer.test()

    return training_results, test_results


if __name__ == "__main__":
    main()
