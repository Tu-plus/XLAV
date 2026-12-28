"""Parallel, hash-verified download of official Linux CUDA wheels.

Dependency versions are read from the official torch wheel metadata. NVIDIA
and Triton wheels use PyPI's published SHA256; torch uses its official index.
"""
import concurrent.futures as cf
import email
import hashlib
import html
import json
import math
import re
import threading
import time
import urllib.request
from pathlib import Path
from packaging.requirements import Requirement

ROOT=Path(__file__).resolve().parent
CACHE=ROOT/'setup_cache'/'linux_wheels'
PARTS=CACHE/'parts'
PART=4*1024*1024
ENV=dict(os_name='posix',sys_platform='linux',platform_machine='x86_64',platform_system='Linux',
         python_version='3.12',python_full_version='3.12.3',implementation_name='cpython',
         implementation_version='3.12.3',platform_python_implementation='CPython',
         platform_release='',platform_version='',extra='')

def get(url):
 for attempt in range(5):
  try:
   with urllib.request.urlopen(url,timeout=60) as response:return response.read()
  except Exception:
   if attempt==4:raise
   time.sleep(2**attempt)

def official(name,version):
 index=get(f'https://download.pytorch.org/whl/cu128/{name}/').decode()
 needle=f'{name}-{version}%2Bcu128-cp312-cp312-manylinux_2_28_x86_64.whl#sha256='
 for url in re.findall(r'href="([^"]+)"',index):
  if needle in url:
   url=html.unescape(url);url,sha=url.split('#sha256=')
   url=url.replace('https://download-r2.pytorch.org/','https://download.pytorch.org/')
   request=urllib.request.Request(url,headers={'Range':'bytes=0-0'})
   with urllib.request.urlopen(request,timeout=60) as response:
    size=int(response.headers['Content-Range'].split('/')[-1]);response.read(1)
   return dict(name=name,url=url,sha256=sha,size=size,filename=urllib.parse.unquote(url.split('/')[-1]))
 raise RuntimeError(f'Official wheel not found: {name} {version}')

def from_pypi(spec):
 name,version=spec
 data=json.loads(get(f'https://pypi.org/pypi/{name}/{version}/json'))
 for file in data['urls']:
  filename=file['filename']
  if filename.endswith('.whl') and 'x86_64' in filename and 'manylinux' in filename and ('-cp312-' in filename or '-py3-' in filename or '-py2.py3-' in filename):
   return dict(name=name,url=file['url'],sha256=file['digests']['sha256'],size=file['size'],filename=filename)
 raise RuntimeError(f'Linux wheel not found: {name} {version}')

def fetch_part(job):
 wheel,index=job
 start=index*PART;end=min(wheel['size']-1,start+PART-1)
 folder=PARTS/wheel['name'];folder.mkdir(parents=True,exist_ok=True)
 path=folder/f'{index:05}.part'
 if path.exists() and path.stat().st_size==end-start+1:return wheel['name'],index
 for attempt in range(10):
  try:
   req=urllib.request.Request(wheel['url'],headers={'Range':f'bytes={start}-{end}'})
   with urllib.request.urlopen(req,timeout=90) as response,path.open('wb') as output:
    if response.status!=206 or response.headers.get('Content-Range')!=f"bytes {start}-{end}/{wheel['size']}":raise IOError('Invalid Range')
    while block:=response.read(512*1024):output.write(block)
   if path.stat().st_size!=end-start+1:raise IOError('Short range')
   return wheel['name'],index
  except Exception:
   if attempt==9:raise
   time.sleep(min(30,2**attempt))

def verify(wheel):
 output=CACHE/wheel['filename']
 if output.exists() and output.stat().st_size==wheel['size']:
  digest=hashlib.file_digest(output.open('rb'),'sha256').hexdigest()
  if digest==wheel['sha256']:return
 digest=hashlib.sha256()
 with output.open('wb') as stream:
  for i in range(math.ceil(wheel['size']/PART)):
   with (PARTS/wheel['name']/f'{i:05}.part').open('rb') as part:
    while block:=part.read(1024*1024):stream.write(block);digest.update(block)
 if digest.hexdigest()!=wheel['sha256']:raise RuntimeError(f"SHA256 mismatch: {wheel['name']}")
 print(f"WHEEL VERIFIED: {wheel['name']} ({wheel['size']/1e6:.1f} MB)",flush=True)

def main():
 CACHE.mkdir(parents=True,exist_ok=True)
 manifest=CACHE/'manifest.json'
 if manifest.exists():
  wheels=json.loads(manifest.read_text(encoding='utf-8'))
 else:
  torch=official('torch','2.9.1')
  metadata=email.message_from_bytes(get(torch['url']+'.metadata'))
  dependencies=[]
  for value in metadata.get_all('Requires-Dist',[]):
   requirement=Requirement(value)
   if requirement.marker and not requirement.marker.evaluate(ENV):continue
   if requirement.name.startswith('nvidia-') or requirement.name=='triton':
    version=next(spec.version for spec in requirement.specifier if spec.operator=='==')
    dependencies.append((requirement.name,version))
  print('Pinned Linux CUDA dependencies:',dependencies,flush=True)
  with cf.ThreadPoolExecutor(max_workers=6) as pool:wheels=[torch,official('torchvision','0.24.1'),*pool.map(from_pypi,dependencies)]
  manifest.write_text(json.dumps(wheels,indent=2),encoding='utf-8')
 pending=[];counts={}
 for wheel in wheels:
  output=CACHE/wheel['filename']
  if output.exists() and output.stat().st_size==wheel['size'] and hashlib.file_digest(output.open('rb'),'sha256').hexdigest()==wheel['sha256']:continue
  count=math.ceil(wheel['size']/PART);counts[wheel['name']]=count
  pending.extend((wheel,i) for i in range(count))
 print(f'{len(wheels)} official wheels, {sum(w["size"] for w in wheels)/1e9:.2f} GB total, {len(pending)} ranges remaining',flush=True)
 byname={wheel['name']:wheel for wheel in wheels}
 with cf.ThreadPoolExecutor(max_workers=8) as pool:
  futures=[pool.submit(fetch_part,job) for job in pending]
  for done,future in enumerate(cf.as_completed(futures),1):
   name,index=future.result();counts[name]-=1
   if done%24==0:print(f'ranges complete {done}/{len(pending)}',flush=True)
   if counts[name]==0:verify(byname[name])
 for wheel in wheels:
  output=CACHE/wheel['filename']
  if hashlib.file_digest(output.open('rb'),'sha256').hexdigest()!=wheel['sha256']:raise RuntimeError(f"Final hash failed: {wheel['name']}")
 (CACHE/'ALL_VERIFIED').write_text('Official wheel hashes verified.\n',encoding='ascii')
 print('ALL LINUX CUDA WHEELS VERIFIED',flush=True)

if __name__=='__main__':main()
