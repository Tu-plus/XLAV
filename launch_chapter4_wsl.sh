#!/usr/bin/env bash
set -euo pipefail
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ ! -x .venv-wsl/bin/python ]; then
  python3 -m venv --without-pip --copies .venv-wsl
fi
PY='.venv-wsl/bin/python'
if ! "$PY" -m pip --version >/dev/null 2>&1; then
  mkdir -p setup_cache
  curl -fsSL https://bootstrap.pypa.io/get-pip.py -o setup_cache/get-pip-linux.py
  "$PY" setup_cache/get-pip-linux.py
fi
mkdir -p results/chapter4_main
stage() {
  "$PY" - "$1" <<'PYCODE'
import json,os,sys,time
from pathlib import Path
path=Path('results/chapter4_main/status.json')
info=dict(state='preparing',stage=sys.argv[1],runtime='wsl',pid=os.getppid(),updated_at=time.strftime('%Y-%m-%d %H:%M:%S'))
tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(info),encoding='utf-8');tmp.replace(path)
PYCODE
}
trap 'stage failed_wsl_pipeline' ERR
stage waiting_wsl_cuda_download
if [ "${1:-}" = '--wait-download' ]; then
  while [ ! -f setup_cache/linux_wheels/ALL_VERIFIED ]; do sleep 5; done
elif [ ! -f setup_cache/linux_wheels/ALL_VERIFIED ]; then
  "$PY" -m pip install packaging --disable-pip-version-check
  "$PY" -u download_wsl_cuda.py > setup_wsl_download.log 2>&1
fi
stage installing_wsl_cuda
"$PY" -m pip install --find-links setup_cache/linux_wheels 'torch==2.9.1+cu128' 'torchvision==0.24.1+cu128' --disable-pip-version-check > setup_wsl_install.log 2>&1
stage installing_wsl_requirements
"$PY" -m pip install -r requirements-dev.txt --disable-pip-version-check >> setup_wsl_install.log 2>&1
"$PY" -m pip check > setup_wsl_pip_check.log 2>&1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 MPLBACKEND=Agg PYTHONUNBUFFERED=1 PYTHONIOENCODING=utf-8
stage checking_wsl_cuda
"$PY" -u verify_cuda.py > setup_wsl_verify_cuda.log 2>&1
stage checking_wsl_pipeline
"$PY" -m unittest discover -s tests -v > setup_wsl_tests.log 2>&1
"$PY" -m pip freeze > chapter4/environment_locked.txt
stage starting_main_experiments
"$PY" -u run_chapter4.py > setup_main.log 2>&1
