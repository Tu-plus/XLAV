"""Read progress without importing any ML package."""
import csv
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parent
out=ROOT/'results'/'chapter4_main'
status=out/'status.json'
if status.exists():
 print(status.read_text(encoding='utf-8'))
 history=out/'history.csv'
 if history.exists():
  with history.open(newline='',encoding='utf-8') as stream:rows=list(csv.DictReader(stream))
  if rows: print('Latest epoch:',json.dumps(rows[-1],ensure_ascii=False))
else:
 print('Training has not started.')
 print('CIFAR-10 verified:',(ROOT/'data'/'CIFAR10_VERIFIED').exists())
 for name in ('setup_torch_parallel.log','setup_dependencies.log'):
  p=ROOT/name
  if p.exists(): print(name,':','\n'.join(p.read_text(encoding='utf-8',errors='replace').splitlines()[-3:]))
