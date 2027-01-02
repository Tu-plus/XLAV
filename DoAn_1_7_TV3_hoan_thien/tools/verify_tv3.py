"""Audit existing completed ViT runs without training or changing checkpoints."""
import csv
import json
import statistics
from pathlib import Path

import torch
from experiment import load_checkpoint, get_loaders, device
from visualize_rollout import attention_rollout

root = Path(__file__).resolve().parents[1]
rows = list(csv.DictReader(open('chapter4/runs_completed.csv')))
history = list(csv.DictReader(open('chapter4/history_completed.csv')))
vit = [r for r in rows if r['model'] == 'vit_tiny_scratch']
assert len(vit) == 3 and {r['seed'] for r in vit} == {'0', '1', '2'}
for r in vit:
    h = [x for x in history if x['run_id'] == r['run_id']]
    assert len(h) == 100 and {int(x['epoch']) for x in h} == set(range(1, 101))
row = next(r for r in vit if r['seed'] == '0')
model, payload = load_checkpoint(row['checkpoint'])
_, _, test, _ = get_loaders(dict(payload['cfg'], num_workers=0))
x, y = next(iter(test))
with torch.inference_mode():
    heat, logits = attention_rollout(model, x[:4].to(device))
pred = logits.argmax(1).cpu().tolist()
assert y[:4].tolist() == [3, 8, 8, 0]
result = {
    'checkpoint': row['checkpoint'], 'epoch': payload['epoch'],
    'test_indices': list(range(4)), 'labels': y[:4].tolist(), 'predictions': pred,
    'rollout_shape': list(heat.shape),
    'top1_mean': statistics.mean(float(r['top1']) for r in vit),
    'top1_sample_std': statistics.stdev(float(r['top1']) for r in vit),
    'last_epochs': [r for r in history if r['model'] == 'vit_tiny_scratch' and r['epoch'] == '100'],
    'training_performed': False,
}
(root / 'evidence' / 'tv3_verification.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
print(json.dumps(result, indent=2))
