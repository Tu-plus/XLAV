"""Create Chapter 4 tables/figures using only completed, real CIFAR runs."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from experiment import device, get_loaders, load_checkpoint
from reporting import export_report, load_results
from visualize_cam import export_gradcam
from visualize_rollout import export_rollout

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results' / 'chapter4_main'
FIGURES = ROOT / 'chapter4' / 'figures'


def save(fig, stem):
    for suffix in ('png', 'pdf'):
        fig.savefig(FIGURES / f'{stem}.{suffix}', bbox_inches='tight', dpi=200)
    plt.close(fig)


@torch.no_grad()
def confusion_figure(row):
    stem = f'confusion_{row.model}_seed0'
    if (FIGURES / f'{stem}.png').exists():
        return
    model, payload = load_checkpoint(row.checkpoint)
    _, _, loader, k = get_loaders(payload['cfg'])
    matrix = np.zeros((k, k), dtype=np.int64)
    predictions, truths = [], []
    for x, y in loader:
        prediction = model(x.to(device)).argmax(1).cpu().numpy()
        truth = y.numpy()
        np.add.at(matrix, (truth, prediction), 1)
        predictions.extend(prediction.tolist())
        truths.extend(truth.tolist())
    np.savez_compressed(OUT / f'predictions_{row.model}_seed0.npz',
                        labels=np.asarray(truths), predictions=np.asarray(predictions), confusion=matrix)
    labels = loader.dataset.classes
    fig, ax = plt.subplots(figsize=(8, 7))
    image = ax.imshow(matrix / matrix.sum(1, keepdims=True), vmin=0, vmax=1, cmap='Blues')
    ax.set(xticks=range(k), yticks=range(k), xticklabels=labels, yticklabels=labels,
           xlabel='Predicted class', ylabel='True class', title=f'{row.model}, seed 0, test set')
    plt.setp(ax.get_xticklabels(), rotation=45, ha='right')
    for i in range(k):
        for j in range(k):
            ax.text(j, i, str(matrix[i, j]), ha='center', va='center', fontsize=7,
                    color='white' if matrix[i, j] / matrix[i].sum() > 0.5 else 'black')
    fig.colorbar(image, ax=ax, label='Fraction within true class')
    save(fig, stem)
    del model
    torch.cuda.empty_cache()


def dataset_examples(cfg):
    if (FIGURES / 'cifar10_examples.png').exists():
        return
    _, val, _, _ = get_loaders(cfg)
    ds = val.dataset.dataset
    labels = np.asarray(ds.targets)
    fig, axes = plt.subplots(2, 5, figsize=(10, 4.5))
    for label, ax in enumerate(axes.flat):
        idx = next(i for i in val.dataset.indices if labels[i] == label)
        ax.imshow(ds.data[idx], interpolation='nearest')
        ax.set_title(ds.classes[label], fontsize=10)
        ax.axis('off')
    fig.suptitle('CIFAR-10: one fixed validation example per class')
    save(fig, 'cifar10_examples')


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    summary = export_report(OUT)
    runs, history = load_results(OUT)
    summary.to_csv(ROOT / 'chapter4' / 'ket_qua_chinh.csv', index=False)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for (model, protocol), frame in history.groupby(['model', 'protocol_id']):
        curve = frame.groupby('epoch').train_loss.agg(['mean', 'std'])
        ax.plot(curve.index, curve['mean'], label=f'{model} (n={frame.seed.nunique()})')
        sd = curve['std'].fillna(0)
        ax.fill_between(curve.index, curve['mean'] - sd, curve['mean'] + sd, alpha=0.15)
    ax.set(xlabel='Epoch', ylabel='Training cross-entropy loss')
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    save(fig, 'training_loss')
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for model, frame in history.groupby('model'):
        curve = frame.groupby('epoch').val_top1.agg(['mean', 'std'])
        ax.plot(curve.index, curve['mean'], label=f'{model} (n={frame.seed.nunique()})')
        sd = curve['std'].fillna(0)
        ax.fill_between(curve.index, curve['mean'] - sd, curve['mean'] + sd, alpha=0.15)
    ax.set(xlabel='Epoch', ylabel='Validation Top-1 (%)')
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    save(fig, 'validation_top1')
    fig, ax = plt.subplots(figsize=(8, 4.5))
    positions = np.arange(len(summary))
    ax.bar(positions, summary.top1_mean, yerr=summary.top1_std.fillna(0), capsize=4, color=['#355f8d', '#21918c', '#b4ce41'][:len(summary)])
    ax.set(xticks=positions, xticklabels=summary.model, ylabel='Test Top-1 (%)', ylim=(0, 100))
    for i, row in enumerate(summary.itertuples()):
        ax.text(i, row.top1_mean + 2, f'{row.top1_mean:.2f}% (n={row.n_seeds})', ha='center', fontsize=9)
    ax.grid(axis='y', alpha=0.2)
    save(fig, 'test_top1')
    for source in ('acc_vs_flops_scratch.png', 'acc_vs_flops_scratch.pdf'):
        (FIGURES / source).write_bytes((OUT / source).read_bytes())
    for row in runs[runs.seed == 0].itertuples():
        confusion_figure(row)
        if row.model == 'resnet18_cbam' and not (FIGURES / 'gradcam_cbam_seed0.png').exists():
            export_gradcam(row.checkpoint, FIGURES / 'gradcam_cbam_seed0.png')
        if row.model == 'vit_tiny_scratch' and not (FIGURES / 'attention_rollout_vit_seed0.png').exists():
            export_rollout(row.checkpoint, FIGURES / 'attention_rollout_vit_seed0.png')
    cfg = json.loads(runs.iloc[0].protocol_json)
    cfg.update(seed=0, data_dir=str(ROOT / 'data'), out_dir=str(OUT))
    dataset_examples(cfg)
    completed = len(runs)
    (ROOT / 'chapter4' / 'result_state.json').write_text(json.dumps(dict(
        completed_runs=completed, planned_runs=9,
        complete=completed == 9 and all(summary.n_seeds == 3),
        rows=json.loads(summary.to_json(orient='records'))), ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    table_lines = [r'\begin{table}[htbp]', r'\centering',
                   (r'\caption{Kết quả chính: 100 epoch, trung bình và độ lệch chuẩn mẫu trên ba seed.}' if completed == 9 and all(summary.n_seeds == 3) else r'\caption{Kết quả tạm thời; xem cột số seed trước khi kết luận.}'),
                   r'\begin{tabular}{lrrrrr}', r'\hline',
                   r'Mô hình & Seed & Top-1 (\%) & Params (M) & GFLOPs & Latency (ms)' + r'\\', r'\hline']
    for row in summary.itertuples():
        name = row.model.replace('_', r'\_')
        accuracy = f'{row.top1_mean:.2f}'
        if pd.notna(row.top1_std):
            accuracy = '$' + f'{row.top1_mean:.2f}' + r' \pm ' + f'{row.top1_std:.2f}' + '$'
        gf = '--' if pd.isna(row.gflops) else f'{row.gflops:.4f}'
        table_lines.append(f'{name} & {row.n_seeds} & {accuracy} & {row.params_M:.3f} & {gf} & {row.latency_ms:.3f}' + r'\\')
    table_lines.extend([r'\hline', r'\end{tabular}', r'\end{table}'])
    (ROOT / 'chapter4' / 'ket_qua_chinh.tex').write_text('\n'.join(table_lines) + '\n', encoding='utf-8')
    print(summary.to_string(index=False))


if __name__ == '__main__':
    main()
