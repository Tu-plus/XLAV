"""Aggregate matched protocols and distinct seeds; export report figures."""
from pathlib import Path
import warnings

import matplotlib.pyplot as plt
import pandas as pd


def load_results(out_dir):
    out_dir = Path(out_dir)
    runs = pd.read_csv(out_dir / "runs.csv")
    history = pd.read_csv(out_dir / "history.csv")
    if runs.empty:
        raise ValueError("No completed experiments")
    if runs.duplicated(["protocol_id", "seed"]).any():
        warnings.warn("Repeated protocol/seed found; retaining the latest completed run")
        runs = runs.drop_duplicates(["protocol_id", "seed"], keep="last")
    history = history[history.run_id.isin(runs.run_id)]
    return runs, history


def summarize(runs):
    return runs.groupby(["protocol_id", "model", "dataset", "pretrained"], dropna=False).agg(
        top1_mean=("top1", "mean"), top1_std=("top1", "std"),
        top5_mean=("top5", "mean"), n_seeds=("seed", "nunique"),
        params_M=("params_M", "first"), gflops=("gflops", "first"),
        flops_unsupported=("flops_unsupported", "first"),
        sec_per_epoch=("sec_per_epoch", "mean"), latency_ms=("latency_ms", "mean"),
        epochs=("epochs", "first"), subset=("subset", "first"),
        optimizer=("optimizer", "first"), lr=("lr", "first"),
        batch=("batch", "first"), img_size=("img_size", "first"),
        pretrain_source=("pretrain_source", "first"), gpu=("gpu", "first"),
    ).reset_index()


def export_report(out_dir):
    out_dir = Path(out_dir)
    runs, history = load_results(out_dir)
    summary = summarize(runs)
    summary.to_csv(out_dir / "summary.csv", index=False)
    for pretrained, suffix in ((False, "scratch"), (True, "pretrained")):
        group = summary[summary.pretrained == pretrained]
        group.to_csv(out_dir / f"summary_{suffix}.csv", index=False)
        if group.empty:
            continue
        fig, ax = plt.subplots(figsize=(8, 5))
        for row in group.itertuples():
            frame = history[history.protocol_id == row.protocol_id]
            curve = frame.groupby("epoch").val_top1.agg(["mean", "std"])
            label = f"{row.model} / {row.dataset} / {row.protocol_id[:6]}"
            ax.plot(curve.index, curve["mean"], label=label)
            spread = curve["std"].fillna(0)
            ax.fill_between(curve.index, curve["mean"] - spread, curve["mean"] + spread, alpha=0.15)
        ax.set(xlabel="Epoch", ylabel="Validation Top-1 (%)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
        _save(fig, out_dir, f"curve_top1_{suffix}")
        fig, ax = plt.subplots(figsize=(8, 5))
        for row in group.dropna(subset=["gflops"]).itertuples():
            ax.scatter(row.gflops, row.top1_mean, s=row.params_M * 10 + 20)
            if pd.notna(row.top1_std):
                ax.errorbar(row.gflops, row.top1_mean, yerr=row.top1_std, fmt="none", capsize=3)
            ax.annotate(f"{row.model}/{row.dataset}/{row.protocol_id[:6]}",
                        (row.gflops, row.top1_mean), xytext=(5, 4), textcoords="offset points", fontsize=7)
        ax.set(xlabel="GFLOPs (fvcore: 1 multiply-add = 1 FLOP)", ylabel="Final test Top-1 (%)")
        ax.grid(alpha=0.3)
        _save(fig, out_dir, f"acc_vs_flops_{suffix}")
    return summary


def _save(fig, out_dir, stem):
    for extension in ("png", "pdf"):
        fig.savefig(out_dir / f"{stem}.{extension}", dpi=200, bbox_inches="tight")
    plt.close(fig)
