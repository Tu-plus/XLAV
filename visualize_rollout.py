"""Class-agnostic attention rollout for a trained ViT-Tiny checkpoint."""
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
import matplotlib.pyplot as plt
from experiment import STATS, device, get_loaders, load_checkpoint


@torch.no_grad()
def attention_rollout(model, inputs):
    if not hasattr(model, 'blocks') or not hasattr(model, 'patch_embed'):
        raise ValueError('A Vision Transformer is required')
    attention, handles, fused = [], [], []
    was_training = model.training
    try:
        model.eval()
        for block in model.blocks:
            layer = block.attn
            fused.append((layer, layer.fused_attn))
            layer.fused_attn = False
            handles.append(layer.attn_drop.register_forward_hook(
                lambda _module, _args, output: attention.append(output.detach())))
        logits = model(inputs)
        if len(attention) != len(model.blocks):
            raise RuntimeError('Not every attention layer was captured')
        tokens = attention[0].shape[-1]
        eye = torch.eye(tokens, device=inputs.device)[None]
        joint = eye.expand(len(inputs), -1, -1)
        for layer in attention:
            matrix = layer.mean(1) + eye
            matrix = matrix / matrix.sum(-1, keepdim=True).clamp_min(1e-8)
            joint = matrix @ joint
        h, w = model.patch_embed.grid_size
        heat = joint[:, 0, model.num_prefix_tokens:].reshape(len(inputs), 1, h, w)
        heat = F.interpolate(heat, inputs.shape[-2:], mode='bilinear', align_corners=False)[:, 0]
        low = heat.flatten(1).amin(1)[:, None, None]
        high = heat.flatten(1).amax(1)[:, None, None]
        heat = (heat - low) / (high - low).clamp_min(1e-8)
        return heat, logits
    finally:
        for handle in handles:
            handle.remove()
        for layer, value in fused:
            layer.fused_attn = value
        model.train(was_training)


def export_rollout(checkpoint, output, count=4):
    model, payload = load_checkpoint(checkpoint)
    if payload['model'] != 'vit_tiny_scratch':
        raise ValueError('This exporter uses the 32x32 scratch ViT preprocessing')
    cfg = payload['cfg']
    _, _, test, _ = get_loaders(cfg)
    x, y = next(iter(test))
    x, y = x[:count].to(device), y[:count]
    heat, logits = attention_rollout(model, x)
    mean, std, _ = STATS[cfg['dataset']]
    rgb = x.cpu().permute(0, 2, 3, 1).numpy()
    rgb = np.clip(rgb * np.asarray(std) + np.asarray(mean), 0, 1)
    fig, axes = plt.subplots(len(x), 2, figsize=(7, 3 * len(x)), squeeze=False)
    for i in range(len(x)):
        axes[i, 0].imshow(rgb[i])
        axes[i, 0].set_title(f'True: {y[i].item()} / Pred: {logits[i].argmax().item()}')
        axes[i, 1].imshow(rgb[i])
        axes[i, 1].imshow(heat[i].cpu().numpy(), cmap='jet', alpha=0.45, vmin=0, vmax=1)
        axes[i, 1].set_title('Class-agnostic attention rollout')
        for ax in axes[i]:
            ax.axis('off')
    fig.suptitle(f"ViT-Tiny, trained epoch {payload['epoch']}")
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=200, bbox_inches='tight')
    plt.close(fig)
    return output
