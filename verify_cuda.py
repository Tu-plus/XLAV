"""Verify CUDA forward/backward on every main architecture before long runs."""
import json
from pathlib import Path
import torch
import torchvision
import timm
from experiment import MODEL_SPECS

def main():
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable')
    print(json.dumps(dict(torch=str(torch.__version__), torchvision=str(torchvision.__version__),
                         timm=str(timm.__version__), cuda=torch.version.cuda,
                         gpu=torch.cuda.get_device_name(0)), ensure_ascii=False), flush=True)
    for name in ('resnet18', 'resnet18_cbam', 'vit_tiny_scratch'):
        model = MODEL_SPECS[name]['build'](10).cuda().train()
        x = torch.randn(2, 3, 32, 32, device='cuda')
        y = torch.tensor([0, 1], device='cuda')
        opt = torch.optim.SGD(model.parameters(), lr=0.001)
        scaler = torch.amp.GradScaler('cuda', init_scale=128)
        with torch.autocast('cuda', dtype=torch.float16):
            logits = model(x)
            loss = torch.nn.functional.cross_entropy(logits, y)
        assert logits.shape == (2, 10) and torch.isfinite(loss)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
        scaler.step(opt); scaler.update(); torch.cuda.synchronize()
        print(f'{name}: CUDA AMP forward/backward PASS', flush=True)
        del model, x, y, logits, loss, opt, scaler
        torch.cuda.empty_cache()

if __name__ == '__main__':main()
