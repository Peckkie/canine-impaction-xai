"""ConvNeXt-T: ImageNet-pretrained modern CNN, all weights fine-tuned."""
import timm

NAME = "convnext_tiny"
KIND = "network"
TIMM_ID = "convnext_tiny.in12k_ft_in1k"
LR = 1e-4
HEAD_PREFIX = "head."


def build(n_classes, img):
    return timm.create_model(TIMM_ID, pretrained=True, num_classes=n_classes)


def param_groups(model, lr):
    """Backbone at lr, new classification head at 10x lr."""
    head = [p for n, p in model.named_parameters() if n.startswith(HEAD_PREFIX)]
    head_ids = {id(p) for p in head}
    body = [p for p in model.parameters() if id(p) not in head_ids]
    return [{"params": body, "lr": lr}, {"params": head, "lr": lr * 10}]
