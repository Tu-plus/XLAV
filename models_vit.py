"""ViT definitions with explicit input resolution and pretraining provenance."""
import timm

PRETRAINED_MODEL = "vit_small_patch16_224.augreg_in21k_ft_in1k"


def build_model(num_classes, pretrained=False):
    if pretrained:
        return timm.create_model(PRETRAINED_MODEL, pretrained=True, num_classes=num_classes)
    return timm.create_model("vit_tiny_patch16_224", pretrained=False,
                             img_size=32, patch_size=4, num_classes=num_classes)


def build_pretrained_architecture(num_classes):
    # Checkpoint restoration must not download or overwrite trained weights.
    return timm.create_model(PRETRAINED_MODEL, pretrained=False, num_classes=num_classes)


SPECS = {
    "vit_tiny_scratch": dict(build=build_model, img_size=32, pretrained=False),
    "vit_small_pretrained": dict(
        build=lambda k: build_model(k, pretrained=True),
        restore_build=build_pretrained_architecture, img_size=224, timm_norm=True,
        pretrained=True, pretrain_source="ImageNet-21k -> ImageNet-1k",
        pretrained_model=PRETRAINED_MODEL),
}
