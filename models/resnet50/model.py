"""ResNet-50: ImageNet-pretrained CNN, all weights fine-tuned."""
import timm

NAME = "resnet50"
KIND = "network"
TIMM_ID = "resnet50.a1_in1k"
LR = 1e-4
HEAD_PREFIX = "fc."


def build(n_classes, img):
    return timm.create_model(TIMM_ID, pretrained=True, num_classes=n_classes)


def param_groups(model, lr):
    """Backbone at lr, new classification head at 10x lr."""
    head = [p for n, p in model.named_parameters() if n.startswith(HEAD_PREFIX)]
    head_ids = {id(p) for p in head}
    body = [p for p in model.parameters() if id(p) not in head_ids]
    return [{"params": body, "lr": lr}, {"params": head, "lr": lr * 10}]
