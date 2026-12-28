"""Grad-CAM from a validation-selected, trained CNN checkpoint."""
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
import matplotlib.pyplot as plt

from experiment import STATS, device, get_loaders, load_checkpoint


def gradcam(model, inputs, targets=None):
    if not hasattr(model, "layer4"):
        raise ValueError("This Grad-CAM implementation targets ResNet models")
    activations = []
    handle = model.layer4[-1].register_forward_hook(lambda _m, _i, output: activations.append(output))
    old_training = model.training
    try:
        model.eval()
        with torch.enable_grad():
            logits = model(inputs)
            if targets is None:
                targets = logits.argmax(1)
            targets = torch.as_tensor(targets, device=inputs.device, dtype=torch.long)
            if targets.shape != (inputs.shape[0],):
                raise ValueError("One target class is required per image")
            selected = logits.gather(1, targets[:, None]).sum()
            gradients = torch.autograd.grad(selected, activations[0])[0]
            weights = gradients.mean((2, 3), keepdim=True)
            cam = (weights * activations[0]).sum(1, keepdim=True).relu()
            cam = F.interpolate(cam, inputs.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
            lo = cam.flatten(1).amin(1)[:, None, None]
            hi = cam.flatten(1).amax(1)[:, None, None]
            cam = (cam - lo) / (hi - lo).clamp_min(1e-8)
        return cam.detach(), logits.detach(), targets.detach()
    finally:
        handle.remove()
        model.train(old_training)


def export_gradcam(checkpoint, output_path, count=4):
    if count < 1:
        raise ValueError("count must be positive")
    model, payload = load_checkpoint(checkpoint)
    cfg = payload["cfg"]
    if payload["model"] != "resnet18_cbam":
        raise ValueError("Use a trained resnet18_cbam checkpoint for the CBAM illustration")
    _, _, test_loader, _ = get_loaders(cfg)
    x, labels = next(iter(test_loader))
    x, labels = x[:count].to(device), labels[:count]
    heatmaps, logits, targets = gradcam(model, x)
    predictions = logits.argmax(1).cpu().tolist()
    mean, std, _ = STATS[cfg["dataset"]]
    rgb = x.detach().cpu().permute(0, 2, 3, 1).numpy()
    rgb = np.clip(rgb * np.asarray(std) + np.asarray(mean), 0, 1)
    fig, axes = plt.subplots(len(x), 2, figsize=(7, 3 * len(x)), squeeze=False)
    for i in range(len(x)):
        axes[i, 0].imshow(rgb[i])
        axes[i, 0].set_title(f"True: {labels[i].item()} / Pred: {predictions[i]}")
        axes[i, 1].imshow(rgb[i])
        axes[i, 1].imshow(heatmaps[i].cpu().numpy(), cmap="jet", alpha=0.45, vmin=0, vmax=1)
        axes[i, 1].set_title(f"Grad-CAM target: {targets[i].item()}")
        for ax in axes[i]:
            ax.axis("off")
    fig.suptitle(f"{payload['model']} | trained epoch {payload['epoch']}")
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return output_path
