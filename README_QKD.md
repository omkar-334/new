# QKD + QAT Training Framework

## ✅ Code Status: Ready to Train

The code is **ready to train any pluggable PyTorch model** with QKD (Quantized Knowledge Distillation) and optional QAT (Quantization-Aware Training).

## What's Implemented

### 1. **QKD (Quantized Knowledge Distillation)**
- ✅ Logit-based KD (Hinton's method)
- ✅ Activation alignment (MSE loss)
- ✅ Contrastive alignment (InfoNCE with memory queue)
- ✅ Causal saliency alignment (GradCAM-based)
- ✅ Quantization regularization (optional)

### 2. **QAT (Quantization-Aware Training)**
- ✅ Model preparation for QAT
- ✅ Automatic fusion for ResNet/MobileNet
- ✅ QAT to quantized conversion
- ✅ Post-training quantization (dynamic/static)

### 3. **Pluggable Model Support**
- ✅ Auto-detection of intermediate layers for hooks
- ✅ Support for ResNet, MobileNet, VGG families
- ✅ Custom model support via explicit layer specification

### 4. **PyTorch Lightning Integration**
- ✅ Full Lightning training pipeline
- ✅ Automatic checkpointing and logging
- ✅ Mixed precision support
- ✅ Gradient accumulation

## Quick Start

### Run the Full Example

```bash
cd new
python full_example.py
```

**Before running**, update the `data_dir` path in `full_example.py`:

```python
data_dir="data/cifar10",  # Update this to your dataset path
```

### Key Features

1. **Automatic Layer Detection**: The framework automatically finds suitable layers for activation hooks
2. **Flexible Configuration**: Enable/disable individual KD components via config
3. **QAT Integration**: Seamlessly combine QAT with KD training
4. **Any Model Architecture**: Works with any PyTorch model (with auto-detection or manual layer specification)

## Configuration Options

### QKD Components

```python
config = create_config(
    # Enable/disable individual components
    use_kd=True,          # Logit-based KD
    use_act=True,         # Activation alignment
    use_contrast=True,     # Contrastive alignment
    use_causal=True,       # Causal saliency alignment
    use_quant=False,       # Quantization regularization
    
    # Loss weights
    lambda_cls=1.0,        # Classification loss weight
    lambda_kd=0.5,         # KD loss weight
    lambda_act=0.5,         # Activation loss weight
    lambda_contrast=0.5,    # Contrastive loss weight
    lambda_causal=0.2,      # Causal loss weight
    lambda_quant=0.01,      # Quantization loss weight
    
    # QAT
    enable_qat=False,      # Prepare model for QAT
)
```

## Architecture Support

### Auto-Detected Models
- **ResNet**: Uses `layer3` (or `layer4` if `layer3` not found)
- **MobileNet**: Uses mid-level feature layer
- **VGG**: Uses mid-level feature layer

### Custom Models
For custom architectures, specify layers explicitly:

```python
from new.utils import get_layer_by_name

# Get specific layer
s_layer = get_layer_by_name(student_model, "layer3")
t_layer = get_layer_by_name(teacher_model, "layer4")

trainer = Trainer(
    config=config,
    model=student,
    train_loader=train_loader,
    val_loader=val_loader,
    teacher=teacher,
    t_layer=t_layer,
    s_layer=s_layer,
)
```

## Training Pipeline

The `full_example.py` demonstrates:

1. **Teacher Training** (optional if you have a pre-trained teacher)
2. **Student Training with QKD**
3. **Optional Quantization** (QAT or PTQ)

## Output Structure

```
checkpoints/
  {dataset_name}/
    {model}_teacher/
      {model}_teacher_best.ckpt
      {model}_teacher_metadata.json
    {model}_qkd_student/
      {model}_qkd_student_best.ckpt
      {model}_qkd_student_metadata.json

logs/
  {dataset_name}/
    {experiment_name}/
      version_X/
        metrics.csv
```

## Known Limitations

1. **Layer Auto-Detection**: May not work for highly custom architectures - specify layers manually
2. **QAT Fusion**: Currently optimized for ResNet/MobileNet - custom models may need manual fusion functions
3. **Memory Queue**: Requires GPU memory for contrastive learning (adjust `memory_size` if needed)

## Troubleshooting

### "Could not auto-detect student layer"
- Solution: Manually specify `s_layer` and `t_layer` when creating Trainer

### "Student activation not captured by hook"
- Solution: Ensure the layer you're hooking actually produces activations (not a sequential container)

### QAT errors
- Solution: For custom models, provide a custom `fuse_fn` or disable QAT (`enable_qat=False`)

## Next Steps

1. **Run `full_example.py`** with your dataset
2. **Adjust config** for your specific use case
3. **Monitor logs** in `logs/{dataset_name}/`
4. **Load checkpoints** for inference or further training

## Example: Custom Model

```python
import torch.nn as nn

class MyCustomModel(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.features = nn.Sequential(...)
        self.classifier = nn.Linear(...)
    
    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)

# Create model
student = MyCustomModel(num_classes=10)

# Get a layer for hooks (e.g., last conv layer in features)
s_layer = student.features[-2]  # Second-to-last layer

# Train with QKD
trainer = Trainer(
    config=config,
    model=student,
    train_loader=train_loader,
    val_loader=val_loader,
    teacher=teacher,
    s_layer=s_layer,  # Explicitly specify
    t_layer=t_layer,
)
```

