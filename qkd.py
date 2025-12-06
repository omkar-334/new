from typing import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

from .hooks import ActivationHook
from .utils import MemoryQueue, ProjectionHead


def _gradcam_from_activation(
    model: nn.Module,
    activation: torch.Tensor,
    logits: torch.Tensor,
    labels: torch.Tensor,
    normalize: bool = True,
):
    """
    Compute Grad-CAM maps by taking gradients of target logits wrt activation tensor.
    - activation: the activation tensor captured by a forward hook (B, C, H, W)
    - logits: model outputs (B, num_classes)
    - labels: target class indices (B,)
    Returns CAM (B, 1, H, W) detached.
    This uses torch.autograd.grad instead of calling .backward(), so it is training-safe.
    """
    B = activation.shape[0]
    # Select the scalar scores for the target classes
    scores = logits[torch.arange(B, device=logits.device), labels]  # (B,)

    # Compute gradients of sum(scores) w.r.t. activation
    # activation must require_grad=True (it will if model has requires_grad params).
    # We set create_graph=False for efficiency and retain_graph=True so the main graph remains.
    grads = torch.autograd.grad(
        outputs=scores.sum(), inputs=activation, retain_graph=True, create_graph=False
    )[0]  # (B, C, H, W)

    # Global-average-pool gradients over spatial dims to get channel weights
    weights = grads.mean(dim=(2, 3), keepdim=True)  # (B, C, 1, 1)

    cam = (weights * activation).sum(dim=1, keepdim=True)  # (B, 1, H, W)
    cam = F.relu(cam)

    if normalize:
        # normalize per-sample to [0,1]
        flat = cam.flatten(start_dim=1)
        max_vals = flat.max(dim=1).values.view(-1, 1, 1, 1)
        cam = cam / (max_vals + 1e-8)

    return cam.detach()


def causal_l2_loss(C_s, C_t):
    """
    Causal alignment loss for saliency map matching.
    C_s, C_t: (B, 1, H, W)
    Normalize and compute MSE.
    """
    bs = C_s.shape[0]

    s = C_s.view(bs, -1)
    t = C_t.view(bs, -1)

    # Normalize as distributions
    s = s / (s.sum(dim=1, keepdim=True) + 1e-8)
    t = t / (t.sum(dim=1, keepdim=True) + 1e-8)

    return F.mse_loss(s, t)


def info_nce_loss(z_s, z_t, negatives=None, temperature=0.07):
    """
    InfoNCE contrastive loss for student-teacher embedding alignment.
    z_s: (B, D) student embeddings
    z_t: (B, D) teacher embeddings (positive pairs)
    negatives: (N, D) negative samples (optional)
    """
    z_s = F.normalize(z_s, dim=1)
    z_t = F.normalize(z_t, dim=1)

    # Positive similarities for batch
    pos_sim = torch.exp((z_s * z_t).sum(dim=1) / temperature)

    if negatives is None:
        # In-batch negatives (cross pairings)
        sim_matrix = torch.matmul(z_s, z_t.T) / temperature  # (B, B)
        exp_all = torch.exp(sim_matrix).sum(dim=1)
        loss = -torch.log(pos_sim / (exp_all + 1e-8))
        return loss.mean()

    # Using explicit negatives
    negatives = F.normalize(negatives, dim=1)
    neg_sim = torch.exp(torch.matmul(z_s, negatives.T) / temperature).sum(dim=1)
    loss = -torch.log(pos_sim / (pos_sim + neg_sim + 1e-8))
    return loss.mean()


def activation_mse_loss(A_s, A_t):
    """
    Activation regression for distillation.
    - Resizes spatial dims if needed
    - Falls back to pooled regression if channel sizes differ
    """
    # Resize spatial dims if different
    if A_s.shape[2:] != A_t.shape[2:]:
        A_t = F.interpolate(
            A_t, size=A_s.shape[2:], mode="bilinear", align_corners=False
        )

    # If channels mismatch, reduce to pooled comparison
    if A_s.shape[1] != A_t.shape[1]:
        v_s = A_s.mean(dim=(2, 3))
        v_t = A_t.mean(dim=(2, 3))
        return F.mse_loss(v_s, v_t)

    return F.mse_loss(A_s, A_t)


def hinton_kd_loss(student_logits, teacher_logits, T=4.0):
    """
    Classic Hinton Knowledge Distillation KL-divergence loss.
    """
    # Student log-softmax
    s_log = F.log_softmax(student_logits / T, dim=1)
    # Teacher softened probabilities
    t_soft = F.softmax(teacher_logits / T, dim=1)

    # KL divergence with batchmean for stability
    loss = F.kl_div(s_log, t_soft, reduction="batchmean") * (T * T)
    return loss


class QKD(nn.Module):
    def __init__(
        self,
        config,
        teacher_model: nn.Module | None,
        student_model: nn.Module,
        t_layer: nn.Module | None,
        s_layer: nn.Module,
        device: str = "cuda",
    ):
        super().__init__()
        self.cfg = config
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")

        # models (do NOT move automatically here — caller / Lightning should move models to proper device)
        self.student = student_model
        self.teacher = teacher_model

        # Freeze teacher params if provided
        if self.teacher is not None:
            self.teacher.eval()
            for p in self.teacher.parameters():
                p.requires_grad = False

        # Hooks (ActivationHook captures forward activations)
        self.s_hook = ActivationHook(s_layer)
        self.t_hook = (
            ActivationHook(t_layer)
            if (self.teacher is not None and t_layer is not None)
            else None
        )

        # projection heads lazy init
        self.proj_s: ProjectionHead | None = None
        self.proj_t: ProjectionHead | None = None
        self.proj_dim = getattr(self.cfg, "proj_dim", 128)

        # memory queue
        self.memory = MemoryQueue(
            dim=self.proj_dim,
            capacity=getattr(self.cfg, "memory_size", 4096),
            device=self.device,
        )

        # losses
        self.ce = nn.CrossEntropyLoss()

    def _init_projections_if_needed(self):
        if self.proj_s is None:
            act = self.s_hook.activation
            if act is None:
                return
            C_s = act.shape[1]
            self.proj_s = ProjectionHead(C_s, proj_dim=self.proj_dim).to(self.device)
        if self.teacher is not None and self.t_hook is not None and self.proj_t is None:
            act_t = self.t_hook.activation
            if act_t is None:
                return
            C_t = act_t.shape[1]
            self.proj_t = ProjectionHead(C_t, proj_dim=self.proj_dim).to(self.device)

    def forward(self, imgs: torch.Tensor, labels: torch.Tensor):
        """
        imgs, labels are already on correct device (Lightning handles device)
        returns total_loss (tensor) and dict of individual loss terms (tensors)
        """
        imgs = imgs.to(self.device)
        labels = labels.to(self.device)

        loss_dict = {}
        total_loss = 0.0

        # Student forward
        s_logits = self.student(imgs)
        A_s = self.s_hook.activation
        if A_s is None:
            raise RuntimeError(
                "Student activation not captured by hook. Check s_layer."
            )

        # Teacher forward (if present)
        if self.teacher is not None:
            # teacher forward with grad disabled at param level but autograd enabled so we can compute saliency
            with torch.set_grad_enabled(True):
                t_logits = self.teacher(imgs)
                A_t = self.t_hook.activation if self.t_hook is not None else None
        else:
            t_logits = None
            A_t = None

        # Ensure projection heads exist
        self._init_projections_if_needed()
        # In case projections still None (hooks didn't run), raise
        if self.proj_s is None:
            raise RuntimeError(
                "Projection head for student not initialized (hook issue)."
            )

        # ----- CE loss
        loss_ce = self.ce(s_logits, labels)
        total_loss = total_loss + getattr(self.cfg, "lambda_cls", 1.0) * loss_ce
        loss_dict["ce"] = loss_ce.detach()

        # ----- KD logits loss
        if getattr(self.cfg, "use_kd", False) and t_logits is not None:
            loss_kd = hinton_kd_loss(
                s_logits, t_logits, T=getattr(self.cfg, "temperature", 4.0)
            )
            total_loss = total_loss + getattr(self.cfg, "lambda_kd", 0.5) * loss_kd
            loss_dict["kd"] = loss_kd.detach()
        else:
            loss_dict["kd"] = torch.tensor(0.0, device=self.device)

        # ----- Activation regression
        if getattr(self.cfg, "use_act", False) and (A_t is not None):
            loss_act = activation_mse_loss(A_s, A_t)
            total_loss = total_loss + getattr(self.cfg, "lambda_act", 0.5) * loss_act
            loss_dict["act"] = loss_act.detach()
        else:
            loss_dict["act"] = torch.tensor(0.0, device=self.device)

        # ----- Contrastive alignment (InfoNCE)
        if getattr(self.cfg, "use_contrast", False) and (A_t is not None):
            z_s = self.proj_s(A_s)  # (B, D)
            with torch.no_grad():
                # teacher projection is not learned (we don't backprop through teacher)
                # if proj_t None ensure initialization
                if self.proj_t is None:
                    # initialize proj_t now using teacher activation channel dims
                    self._init_projections_if_needed()
                z_t = self.proj_t(A_t)

            negatives = None
            if getattr(self.cfg, "memory_size", 0) > 0 and (
                self.memory.ptr > 0 or self.memory.full
            ):
                negatives = self.memory.sample()

            loss_contrast = info_nce_loss(
                z_s, z_t, negatives, temperature=getattr(self.cfg, "temperature", 0.07)
            )
            total_loss = (
                total_loss + getattr(self.cfg, "lambda_contrast", 0.5) * loss_contrast
            )
            loss_dict["contrast"] = loss_contrast.detach()

            # enqueue teacher embeddings
            self.memory.enqueue(z_t.detach())
        else:
            loss_dict["contrast"] = torch.tensor(0.0, device=self.device)

        # ----- Causal saliency alignment using autograd-gradient-based GradCAM
        if getattr(self.cfg, "use_causal", False) and (self.teacher is not None):
            # compute teacher saliency: requires autograd on activations (teacher params have requires_grad=False)
            # use the captured activation and logits
            if A_t is None:
                raise RuntimeError("Teacher activation hook missing for causal loss.")
            C_t = _gradcam_from_activation(
                self.teacher, A_t, t_logits, labels, normalize=True
            )

            # compute student saliency - student activations require grad; note we must allow graph retention
            C_s = _gradcam_from_activation(
                self.student, A_s, s_logits, labels, normalize=True
            )

            loss_causal = causal_l2_loss(C_s, C_t)
            total_loss = (
                total_loss + getattr(self.cfg, "lambda_causal", 0.2) * loss_causal
            )
            loss_dict["causal"] = loss_causal.detach()
        else:
            loss_dict["causal"] = torch.tensor(0.0, device=self.device)

        # ----- Quantization regularizer (optional)
        if getattr(self.cfg, "use_quant", False):
            q_loss = self._quantization_loss()
            total_loss = total_loss + getattr(self.cfg, "lambda_quant", 0.01) * q_loss
            loss_dict["quant"] = q_loss.detach()
        else:
            loss_dict["quant"] = torch.tensor(0.0, device=self.device)

        return total_loss, loss_dict

    def _quantization_loss(self) -> torch.Tensor:
        """
        Quantization-aware training (QAT) loss.
        Combines:
            - Weight quantization stability loss
            - Activation quantization stability loss
        Uses real quantization math: round(x/scale) * scale
        """
        # ------------------------------
        # 1. Weight Quantization Loss
        # ------------------------------
        num_bits = getattr(self.cfg, "quant_bits", 8)
        qmax = 2 ** (num_bits - 1) - 1
        eps = 1e-8

        weight_loss = torch.tensor(0.0, device=self.device)
        num_modules = 0

        for module in self.student.modules():
            if isinstance(module, (nn.Conv2d, nn.Linear)):
                W = module.weight

                # per-channel scale for conv layers
                if isinstance(module, nn.Conv2d):
                    W_flat = W.flatten(1)  # (C_out, *)
                    max_vals = W_flat.abs().max(dim=1)[0]
                    scale = (max_vals / (qmax + eps)).view(-1, 1, 1, 1)
                else:
                    scale = W.abs().max() / (qmax + eps)

                W_q = torch.round(W / (scale + eps)) * scale
                weight_loss += F.mse_loss(W, W_q)
                num_modules += 1

        if num_modules > 0:
            weight_loss = weight_loss / num_modules

        # ------------------------------
        # 2. Activation Quantization Loss
        # ------------------------------
        # Use LAST student activation A_s captured by s_hook
        A_s = self.s_hook.activation
        if A_s is None:
            activation_loss = torch.tensor(0.0, device=self.device)
        else:
            max_A = A_s.abs().max()
            scale_A = max_A / (qmax + eps)
            A_q = torch.round(A_s / (scale_A + eps)) * scale_A
            activation_loss = F.mse_loss(A_s, A_q)

        # ------------------------------
        # Final QAT Loss = Weighted Sum
        # ------------------------------
        return weight_loss + activation_loss

    # ---------------------------
    # Convenience quantization helpers (call from outside)
    # ---------------------------
    def prepare_for_qat(self, backend: str = "fbgemm", fuse_fn: Callable | None = None):
        """
        Prepare the student model for QAT in-place.
        """
        from .qat import auto_fuse_fn_for_model, prepare_qat

        if fuse_fn is None:
            fuse_fn = auto_fuse_fn_for_model(self.student)
        self.student = prepare_qat(
            self.student, backend=backend, fuse_fn=fuse_fn, inplace=True
        )
        self.student.to(self.device)
        return self.student

    def convert_student_qat(self, inplace: bool = False) -> nn.Module:
        from .qat import convert_qat

        return convert_qat(self.student, inplace=inplace)

    def apply_ptq_dynamic(self) -> nn.Module:
        from .qat import quantize_dynamic

        return quantize_dynamic(self.student, inplace=False)

    def prepare_static_ptq_and_calibrate(
        self,
        calibration_loader,
        backend: str = "fbgemm",
        fuse_fn: Callable | None = None,
        num_batches: int = 10,
    ) -> nn.Module:
        from .qat import (
            auto_fuse_fn_for_model,
            convert_static_ptq,
            prepare_static_ptq,
        )

        if fuse_fn is None:
            fuse_fn = auto_fuse_fn_for_model(self.student)
        m = prepare_static_ptq(self.student, backend=backend, fuse_fn=fuse_fn)
        m.to(self.device)
        m.eval()
        # calibration
        with torch.no_grad():
            for i, (imgs, _) in enumerate(calibration_loader):
                imgs = imgs.to(self.device)
                m(imgs)
                if i + 1 >= num_batches:
                    break
        qmodel = convert_static_ptq(m, inplace=False)
        return qmodel
