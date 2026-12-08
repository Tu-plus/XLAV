"""Shared, reproducible CIFAR training protocol for CNN and ViT."""
import csv
import hashlib
import json
import os
import random
import time
import uuid
import warnings
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import timm
import torch
import torchvision
import torchvision.transforms as T
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset

from models_cnn import SPECS as CNN_SPECS
from models_vit import SPECS as VIT_SPECS

STATS = {
    "cifar10": ((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616), 10),
    "cifar100": ((0.5071, 0.4865, 0.4409), (0.2673, 0.2564, 0.2762), 100),
}
CFG = dict(dataset="cifar10", subset=10000, epochs=3, batch=128, lr=0.05,
           optimizer="sgd", weight_decay=5e-4, amp=True, seed=0, split_seed=0,
           val_fraction=0.1, num_workers=2, data_dir="data", out_dir="results")
device = "cuda" if torch.cuda.is_available() else "cpu"


class TinyCNN(nn.Module):
    def __init__(self, k):
        super().__init__()
        self.f = nn.Sequential(nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                               nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                               nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.fc = nn.Linear(64, k)

    def forward(self, x):
        return self.fc(self.f(x))


MODEL_SPECS = {"tiny_cnn": dict(build=TinyCNN, img_size=32, pretrained=False),
               **CNN_SPECS, **VIT_SPECS}


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def seed_worker(_worker_id):
    seed = torch.initial_seed() % (2**32)
    random.seed(seed)
    np.random.seed(seed)


def validate_cfg(cfg):
    if cfg["dataset"] not in STATS:
        raise ValueError("dataset must be cifar10 or cifar100")
    if cfg["optimizer"] not in ("sgd", "adamw"):
        raise ValueError("optimizer must be sgd or adamw")
    for key in ("epochs", "batch"):
        if not isinstance(cfg[key], int) or isinstance(cfg[key], bool) or cfg[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    if cfg["subset"] is not None and (not isinstance(cfg["subset"], int) or cfg["subset"] < 1):
        raise ValueError("subset must be a positive integer or None")
    if not 0 < cfg["val_fraction"] < 1:
        raise ValueError("val_fraction must be between zero and one")
    if not np.isfinite(cfg["lr"]) or cfg["lr"] <= 0 or cfg["weight_decay"] < 0:
        raise ValueError("invalid learning rate or weight decay")
    if cfg["num_workers"] < 0:
        raise ValueError("num_workers must be nonnegative")


def split_indices(targets, val_fraction, split_seed, subset=None):
    """Fixed stratified validation split; subset is taken only from training."""
    targets = np.asarray(targets)
    rng = np.random.default_rng(split_seed)
    train, val = [], []
    for label in np.unique(targets):
        indices = rng.permutation(np.flatnonzero(targets == label))
        count = min(len(indices) - 1, max(1, round(len(indices) * val_fraction)))
        if count < 1:
            raise ValueError("Each class needs at least two samples")
        val.extend(indices[:count].tolist())
        train.extend(indices[count:].tolist())
    train = rng.permutation(train).tolist()
    if subset is not None:
        if subset > len(train):
            raise ValueError(f"subset={subset} exceeds training split ({len(train)})")
        train = train[:subset]
    return train, sorted(val)


def get_loaders(cfg, img_size=32, mean=None, std=None):
    validate_cfg(cfg)
    m, s, k = STATS[cfg["dataset"]]
    norm = T.Normalize(m if mean is None else mean, s if std is None else std)
    # Same CIFAR-space augmentation before optional pretrained-model resizing.
    resize = [T.Resize((img_size, img_size), interpolation=T.InterpolationMode.BICUBIC,
                       antialias=True)] if img_size != 32 else []
    train_tf = T.Compose([T.RandomCrop(32, padding=4), T.RandomHorizontalFlip(),
                           *resize, T.ToTensor(), norm])
    eval_tf = T.Compose([*resize, T.ToTensor(), norm])
    dataset = torchvision.datasets.CIFAR10 if cfg["dataset"] == "cifar10" else torchvision.datasets.CIFAR100
    train_ds = dataset(cfg["data_dir"], train=True, download=True, transform=train_tf)
    val_ds = dataset(cfg["data_dir"], train=True, download=True, transform=eval_tf)
    test_ds = dataset(cfg["data_dir"], train=False, download=True, transform=eval_tf)
    train_idx, val_idx = split_indices(train_ds.targets, cfg["val_fraction"], cfg["split_seed"], cfg["subset"])
    common = dict(num_workers=cfg["num_workers"], pin_memory=device == "cuda", worker_init_fn=seed_worker,
                  persistent_workers=cfg["num_workers"] > 0)
    loaders = [DataLoader(ds, batch_size=batch, shuffle=shuffle,
                          generator=torch.Generator().manual_seed(cfg["seed"] + offset), **common)
               for offset, (ds, batch, shuffle) in enumerate([
                   (Subset(train_ds, train_idx), cfg["batch"], True),
                   (Subset(val_ds, val_idx), 256, False), (test_ds, 256, False)])]
    return *loaders, k


def autocast(amp):
    return torch.autocast("cuda", dtype=torch.float16) if amp else nullcontext()


@torch.no_grad()
def evaluate(model, loader, amp=False):
    model.eval()
    correct1 = correct5 = n = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        with autocast(amp and device == "cuda"):
            logits = model(x)
        top = logits.topk(min(5, logits.shape[1]), dim=1).indices
        correct1 += (top[:, 0] == y).sum().item()
        correct5 += (top == y[:, None]).any(1).sum().item()
        n += y.numel()
    if n == 0:
        raise ValueError("Cannot evaluate an empty loader")
    return 100 * correct1 / n, 100 * correct5 / n


def count_params(model):
    return sum(p.numel() for p in model.parameters()) / 1e6


def measure_flops(model, size):
    """fvcore convention: one multiply-add = one FLOP. Log uncounted ops."""
    from fvcore.nn import FlopCountAnalysis
    old_training = model.training
    fused = [(m, m.fused_attn) for m in model.modules() if hasattr(m, "fused_attn")]
    try:
        model.eval()
        for m, _ in fused:
            m.fused_attn = False
        x = torch.zeros(1, 3, size, size, device=device)
        with torch.no_grad():
            analysis = FlopCountAnalysis(model, x)
            analysis.unsupported_ops_warnings(False).uncalled_modules_warnings(False)
            total = analysis.total() / 1e9
            unsupported = dict(analysis.unsupported_ops())
        if unsupported:
            warnings.warn(f"FLOPs omit unsupported ops: {unsupported}")
        return total, unsupported
    except (RuntimeError, NotImplementedError, ValueError) as exc:
        warnings.warn(f"FLOP measurement failed: {exc}")
        return None, {"measurement_error": str(exc)}
    finally:
        for m, value in fused:
            m.fused_attn = value
        model.train(old_training)


def gflops(model, size):
    return measure_flops(model, size)[0]


@torch.no_grad()
def latency_ms(model, size, n=50, warm=10):
    if n < 1 or warm < 0:
        raise ValueError("Invalid timing iteration counts")
    old_training = model.training
    model.eval()
    x = torch.zeros(1, 3, size, size, device=device)
    try:
        for _ in range(warm):
            model(x)
        if device == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(n):
            model(x)
        if device == "cuda":
            torch.cuda.synchronize()
        return (time.perf_counter() - start) * 1000 / n
    finally:
        model.train(old_training)


def make_optimizer(model, cfg):
    if cfg["optimizer"] == "sgd":
        return torch.optim.SGD(model.parameters(), lr=cfg["lr"], momentum=0.9,
                               weight_decay=cfg["weight_decay"])
    if cfg["optimizer"] == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    raise ValueError("Unknown optimizer")


def append_csv(path, rows):
    if not rows:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists() and path.stat().st_size > 0
    if exists:
        with path.open(newline="", encoding="utf-8") as stream:
            if next(csv.reader(stream)) != list(rows[0]):
                raise ValueError(f"CSV schema mismatch: use a new out_dir for {path}")
    with path.open("a", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        if not exists:
            writer.writeheader()
        writer.writerows(rows)


def normalization(spec, model):
    if spec.get("timm_norm"):
        config = timm.data.resolve_model_data_config(model)
        return config["mean"], config["std"]
    return None, None


def load_checkpoint(path):
    # Only load checkpoints from a trusted source. These files contain plain tensors/metadata.
    payload = torch.load(path, map_location=device, weights_only=True)
    spec = MODEL_SPECS[payload["model"]]
    build = spec.get("restore_build", spec["build"])
    model = build(STATS[payload["cfg"]["dataset"]][2]).to(device)
    model.load_state_dict(payload["state_dict"], strict=True)
    return model.eval(), payload


def run_experiment(cfg, name):
    cfg = dict(CFG, **cfg)
    validate_cfg(cfg)
    set_seed(cfg["seed"])
    spec = MODEL_SPECS[name]
    model = spec["build"](STATS[cfg["dataset"]][2]).to(device)
    mean, std = normalization(spec, model)
    tr, va, te, k = get_loaders(cfg, spec["img_size"], mean, std)
    opt = make_optimizer(model, cfg)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["epochs"])
    amp = bool(cfg["amp"] and device == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    run_id = f"{name}_{cfg['dataset']}_s{cfg['seed']}_{uuid.uuid4().hex[:12]}"
    out_dir = Path(cfg["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = out_dir / f"{run_id}.pth"
    params = count_params(model)
    gf, unsupported = measure_flops(model, spec["img_size"])
    hardware = torch.cuda.get_device_name(0) if device == "cuda" else "cpu"
    # Seeds are replicates; other configuration/runtime differences get distinct groups.
    protocol = {key: value for key, value in cfg.items()
                if key not in ("seed", "out_dir", "data_dir")}
    protocol.update(model=name, img_size=spec["img_size"], pretrained=spec.get("pretrained", False),
                    pretrain_source=spec.get("pretrain_source", "none"),
                    pretrained_model=spec.get("pretrained_model", "none"),
                    mean=list(mean or STATS[cfg["dataset"]][0]),
                    std=list(std or STATS[cfg["dataset"]][1]),
                    hardware=hardware, device=device, amp=amp, torch=str(torch.__version__),
                    torchvision=str(torchvision.__version__), timm=str(timm.__version__),
                    cpu_threads=torch.get_num_threads())
    protocol_id = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()[:16]
    print(f"{run_id}: {params:.3f}M params, {gf} GFLOPs; train/val/test={len(tr.dataset)}/{len(va.dataset)}/{len(te.dataset)}")
    # Reset RNG after architecture-specific initialization/profiling.
    set_seed(cfg["seed"])
    hist, best = [], -1.0
    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        if device == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        total_loss, n = 0.0, 0
        current_lr = opt.param_groups[0]["lr"]
        for i, (x, y) in enumerate(tr):
            x, y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            with autocast(amp):
                loss = F.cross_entropy(model(x), y)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss in epoch {epoch}")
            if epoch == 1 and i == 0:
                print(f"first loss={loss.item():.3f}, ln(K)={np.log(k):.3f}")
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            total_loss += loss.item() * y.numel()
            n += y.numel()
        if device == "cuda":
            torch.cuda.synchronize()
        sec = time.perf_counter() - start
        sched.step()
        val1, val5 = evaluate(model, va, amp)
        row = dict(run_id=run_id, protocol_id=protocol_id, model=name, dataset=cfg["dataset"],
                   seed=cfg["seed"], epoch=epoch, lr=current_lr, train_loss=total_loss / n,
                   val_top1=val1, val_top5=val5, epoch_sec=sec)
        hist.append(row)
        append_csv(out_dir / "history.csv", [row])
        if val1 > best:
            best = val1
            payload = dict(state_dict=model.state_dict(), model=name, cfg=cfg, epoch=epoch,
                           val_top1=val1, run_id=run_id, protocol_id=protocol_id,
                           protocol=protocol)
            temp = checkpoint.with_suffix(".tmp")
            torch.save(payload, temp)
            os.replace(temp, checkpoint)
        print(f"epoch {epoch}/{cfg['epochs']} loss={total_loss/n:.4f} val_top1={val1:.2f}% ({sec:.2f}s)")
    payload = torch.load(checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(payload["state_dict"])
    # Exactly one test evaluation, after validation-based checkpoint selection.
    top1, top5 = evaluate(model, te, amp=False)
    lat = latency_ms(model, spec["img_size"])
    summary = dict(run_id=run_id, protocol_id=protocol_id, model=name,
                   dataset=cfg["dataset"], seed=cfg["seed"], epochs=cfg["epochs"],
                   batch=cfg["batch"], lr=cfg["lr"], optimizer=cfg["optimizer"],
                   weight_decay=cfg["weight_decay"], amp=amp, subset=cfg["subset"],
                   split_seed=cfg["split_seed"], val_fraction=cfg["val_fraction"],
                   n_train=len(tr.dataset), n_val=len(va.dataset), n_test=len(te.dataset),
                   pretrained=spec.get("pretrained", False),
                   pretrain_source=spec.get("pretrain_source", "none"), img_size=spec["img_size"],
                   params_M=params, gflops=gf, flops_unsupported=json.dumps(unsupported, sort_keys=True),
                   best_epoch=payload["epoch"], best_val_top1=best, top1=top1, top5=top5,
                   sec_per_epoch=float(np.mean([h["epoch_sec"] for h in hist])),
                   latency_ms=lat, latency_batch=1, latency_dtype="fp32", gpu=hardware,
                   torch=str(torch.__version__), torchvision=str(torchvision.__version__),
                   timm=str(timm.__version__), checkpoint=str(checkpoint),
                   protocol_json=json.dumps(protocol, sort_keys=True))
    append_csv(out_dir / "runs.csv", [summary])
    return summary
