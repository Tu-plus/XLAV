"""Run the agreed Chapter 4 protocol, export artifacts after every completed run.

No pretrained model is included in the main scratch comparison.
Invoke with .venv/Scripts/python.exe -u run_chapter4.py
"""
import argparse
import atexit
import ctypes
import hashlib
import csv
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODELS = ('resnet18', 'resnet18_cbam', 'vit_tiny_scratch')
SEEDS = (0, 1, 2)


def configuration(model, seed, workers=2):
    return dict(dataset='cifar10', subset=None, epochs=100, batch=128, seed=seed,
                split_seed=0, val_fraction=0.1, num_workers=workers, amp=True,
                optimizer='adamw' if model.startswith('vit') else 'sgd',
                lr=0.0003 if model.startswith('vit') else 0.05,
                weight_decay=0.05 if model.startswith('vit') else 0.0005,
                data_dir=str(ROOT / 'data'), out_dir=str(ROOT / 'results' / 'chapter4_main'))


def atomic_json(path, data):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
    temporary.replace(path)


def completed(out_dir, model, cfg):
    path = out_dir / 'runs.csv'
    if not path.exists():
        return False
    with path.open(newline='', encoding='utf-8') as stream:
        for row in csv.DictReader(stream):
            if row['model'] != model or int(row['seed']) != cfg['seed']:
                continue
            protocol = json.loads(row['protocol_json'])
            if all(protocol.get(key) == value for key, value in cfg.items()
                   if key not in ('seed', 'data_dir', 'out_dir')):
                return True
    return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--plan', action='store_true')
    parser.add_argument('--workers', type=int, default=2)
    args = parser.parse_args()
    jobs = [(model, configuration(model, seed, args.workers)) for seed in SEEDS for model in MODELS]
    if args.plan:
        print(json.dumps([dict(model=model, **cfg) for model, cfg in jobs], indent=2))
        return
    if os.name == 'nt':
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
        atexit.register(lambda: ctypes.windll.kernel32.SetThreadExecutionState(0x80000000))
    import torch
    import torchvision
    import timm
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required for the agreed main experiment. CPU fallback is disabled.')
    out_dir = Path(jobs[0][1]['out_dir'])
    out_dir.mkdir(parents=True, exist_ok=True)
    environment = dict(python=sys.version, platform=platform.platform(),
                       torch=str(torch.__version__), torchvision=str(torchvision.__version__),
                       timm=str(timm.__version__), cuda=torch.version.cuda,
                       gpu=torch.cuda.get_device_name(0),
                       gpu_memory_bytes=torch.cuda.get_device_properties(0).total_memory,
                       cpu_threads=4, training_precision='AMP FP16',
                       evaluation_precision='FP32 test; AMP validation',
                       source_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in ROOT.glob('*.py')},
                       started_at=time.strftime('%Y-%m-%d %H:%M:%S'),
                       protocol=[dict(model=m, **cfg) for m, cfg in jobs])
    atomic_json(out_dir / 'environment.json', environment)
    status = dict(state='running', completed=0, total=len(jobs), pid=os.getpid(), active=None)
    atomic_json(out_dir / 'status.json', status)
    env = dict(os.environ, OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', MPLBACKEND='Agg', PYTHONUNBUFFERED='1')
    for model, cfg in jobs:
        status['active'] = dict(model=model, seed=cfg['seed'])
        status['updated_at'] = time.strftime('%Y-%m-%d %H:%M:%S')
        atomic_json(out_dir / 'status.json', status)
        if not completed(out_dir, model, cfg):
            command = [sys.executable, '-u', 'run.py', 'train', '--models', model,
                       '--seeds', str(cfg['seed']), '--dataset', cfg['dataset'],
                       '--subset', '0', '--epochs', str(cfg['epochs']), '--batch', str(cfg['batch']),
                       '--optimizer', cfg['optimizer'], '--lr', str(cfg['lr']),
                       '--weight-decay', str(cfg['weight_decay']), '--num-workers', str(cfg['num_workers']),
                       '--data-dir', cfg['data_dir'], '--out-dir', cfg['out_dir']]
            print(f"Starting {model} seed={cfg['seed']}", flush=True)
            log = out_dir / f"{model}_seed{cfg['seed']}.log"
            with log.open('a', encoding='utf-8') as output:
                process = subprocess.run(command, cwd=ROOT, env=env, stdout=output, stderr=subprocess.STDOUT)
            if process.returncode:
                status.update(state='failed', exit_code=process.returncode, log=str(log))
                atomic_json(out_dir / 'status.json', status)
                raise SystemExit(f'Training failed; see {log}')
        subprocess.run([sys.executable, 'chapter4_artifacts.py'], cwd=ROOT, env=env, check=True)
        status['completed'] += 1
        atomic_json(out_dir / 'status.json', status)
    status.update(state='complete', active=None, finished_at=time.strftime('%Y-%m-%d %H:%M:%S'))
    atomic_json(out_dir / 'status.json', status)
    print('All nine main runs completed.', flush=True)


if __name__ == '__main__':
    main()
