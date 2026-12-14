"""DINOv3 ViT-B/16: self-supervised foundation model adapted with LoRA.

The backbone stays frozen. Low-rank updates (rank 8) are added to the attention
projections and trained together with a new classification head, which is
about 0.3% of the model's weights.
"""
import timm
import torch
import torch.nn as nn

NAME = "dinov3_lora"
KIND = "network"
TIMM_ID = "vit_base_patch16_dinov3.lvd1689m"
LR = 2e-4
RANK = 8
ALPHA = 16


class LoRA(nn.Module):
    """Low-rank update added to a frozen weight: W + (alpha / r) * B @ A."""

    def __init__(self, weight, r=8, alpha=16):
        super().__init__()
        out_features, in_features = weight.shape
        self.A = nn.Parameter(torch.randn(r, in_features) * 0.01)
        self.B = nn.Parameter(torch.zeros(out_features, r))
        self.scale = alpha / r

    def forward(self, weight):
        return weight + self.scale * (self.B @ self.A).to(weight.dtype)


def add_lora(model, r=RANK, alpha=ALPHA):
    """Freeze the backbone, add LoRA to every attention projection, train the head.

    The update is registered as a parametrization of the weight, so it applies
    however the attention block reads that weight.
    """
    from torch.nn.utils import parametrize
    for p in model.parameters():
        p.requires_grad = False
    targets = [m for n, m in model.named_modules()
               if isinstance(m, nn.Linear) and n.split(".")[-1] in ("qkv", "q_proj", "v_proj")]
    if not targets:
        raise SystemExit("No attention projections found for LoRA")
    for m in targets:
        parametrize.register_parametrization(m, "weight", LoRA(m.weight, r, alpha))
    for n, p in model.named_parameters():
        if n.startswith("head.") or n.endswith((".A", ".B")):
            p.requires_grad = True


def build(n_classes, img):
    model = timm.create_model(TIMM_ID, pretrained=True, num_classes=n_classes, img_size=img)
    add_lora(model)
    return model


def param_groups(model, lr):
    return [{"params": [p for p in model.parameters() if p.requires_grad], "lr": lr}]
