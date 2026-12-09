"""Produce a genuine CIFAR-10 validation image grid without a training dependency."""
import json
import pickle
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
ROOT=Path(__file__).resolve().parent
DATA=ROOT/'data'/'cifar-10-batches-py'
OUT=ROOT/'chapter4'/'figures'
OUT.mkdir(parents=True,exist_ok=True)
arrays=[];labels=[]
for i in range(1,6):
 with (DATA/f'data_batch_{i}').open('rb') as stream:
  part=pickle.load(stream,encoding='latin1')
 arrays.append(part['data']);labels.extend(part['labels'])
images=np.concatenate(arrays).reshape(-1,3,32,32).transpose(0,2,3,1)
labels=np.asarray(labels)
with (DATA/'batches.meta').open('rb') as stream:classes=pickle.load(stream,encoding='latin1')['label_names']
rng=np.random.default_rng(0);val=[];train=[]
for k in range(10):
 idx=rng.permutation(np.flatnonzero(labels==k));val.extend(idx[:500].tolist());train.extend(idx[500:].tolist())
train=rng.permutation(train).tolist();val=sorted(val)
assert not set(train)&set(val)
assert len(train)==45000 and len(val)==5000
font=ImageFont.truetype('C:/Windows/Fonts/times.ttf',32)
titlefont=ImageFont.truetype('C:/Windows/Fonts/timesbd.ttf',36)
canvas=Image.new('RGB',(1600,840),'white');draw=ImageDraw.Draw(canvas)
draw.text((800,35),'CIFAR-10: một mẫu validation cố định mỗi lớp',font=titlefont,fill='black',anchor='mm')
for k,name in enumerate(classes):
 idx=next(i for i in val if labels[i]==k)
 x=48+(k%5)*306;y=95+(k//5)*350
 image=Image.fromarray(images[idx]).resize((224,224),Image.Resampling.NEAREST)
 canvas.paste(image,(x+25,y));draw.text((x+137,y+255),name,font=font,fill='black',anchor='mm')
canvas.save(OUT/'cifar10_examples.png',dpi=(200,200))
canvas.save(OUT/'cifar10_examples.pdf',resolution=200)
manifest=dict(dataset='cifar10',split_seed=0,val_fraction=0.1,n_train=len(train),n_val=len(val),n_test=10000,
 train_per_class=np.bincount(labels[train]).tolist(),val_per_class=np.bincount(labels[val]).tolist(),classes=classes,
 archive_md5='c58f30108f718f92721af3b95e74349a')
(ROOT/'chapter4'/'dataset_split_summary.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(manifest,ensure_ascii=False))
