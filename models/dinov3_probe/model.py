"""DINOv3 ViT-B/16 linear probe: frozen features with logistic regression.

Nothing in the backbone is trained. It is a cheap baseline that shows how far
the pretrained features go without adaptation.
"""
import timm

NAME = "dinov3_probe"
KIND = "probe"
TIMM_ID = "vit_base_patch16_dinov3.lvd1689m"
LR = None
C_GRID = (0.001, 0.01, 0.1, 1.0, 10.0)  # regularisation strengths tried on the validation fold


def build(n_classes, img):
    return timm.create_model(TIMM_ID, pretrained=True, num_classes=0, img_size=img)
