"""Download official CIFAR-10 with verified parallel byte ranges."""
import concurrent.futures
import hashlib
import tarfile
import time
import urllib.request
from pathlib import Path

ROOT=Path(__file__).resolve().parent
URL='https://cave.cs.toronto.edu/kriz/cifar-10-python.tar.gz'
SIZE=170498071
MD5='c58f30108f718f92721af3b95e74349a'
PART=4*1024*1024
DATA=ROOT/'data'
PARTS=DATA/'cifar_parts'
ARCHIVE=DATA/'cifar10_verified.tar.gz'

def fetch(index):
 start=index*PART
 end=min(SIZE-1,start+PART-1)
 path=PARTS/f'{index:03}.part'
 if path.exists() and path.stat().st_size==end-start+1:
  return index
 for attempt in range(5):
  try:
   request=urllib.request.Request(URL,headers={'Range':f'bytes={start}-{end}'})
   with urllib.request.urlopen(request,timeout=60) as response, path.open('wb') as output:
    if response.status!=206 or response.headers.get('Content-Range')!=f'bytes {start}-{end}/{SIZE}':
     raise RuntimeError('Server did not honor exact Range')
    while chunk:=response.read(256*1024):
     output.write(chunk)
   if path.stat().st_size!=end-start+1:
    raise IOError('Incomplete range')
   return index
  except Exception:
   if attempt==4: raise
   time.sleep(2**attempt)

def main():
 PARTS.mkdir(parents=True,exist_ok=True)
 count=(SIZE+PART-1)//PART
 with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:
  for done,index in enumerate(pool.map(fetch,range(count)),1):
   print(f'parts verified {done}/{count}',flush=True)
 with ARCHIVE.open('wb') as output:
  for index in range(count):
   with (PARTS/f'{index:03}.part').open('rb') as part:
    while chunk:=part.read(1024*1024): output.write(chunk)
 digest=hashlib.md5(ARCHIVE.read_bytes()).hexdigest()
 if digest!=MD5: raise RuntimeError(f'MD5 mismatch: {digest}')
 with tarfile.open(ARCHIVE) as archive:
  archive.extractall(DATA,filter='data')
 (DATA/'CIFAR10_VERIFIED').write_text(MD5,encoding='ascii')
 print('CIFAR-10 official MD5 verified and extracted.',flush=True)

if __name__=='__main__': main()
