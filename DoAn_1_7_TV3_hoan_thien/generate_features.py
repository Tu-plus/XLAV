import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch
from experiment import load_checkpoint, get_loaders, STATS, device
out=Path(__file__).resolve().parent/'figures'
rows=list(csv.DictReader(open('chapter4/runs_completed.csv',newline='')))
def model(name):
    row=next(r for r in rows if r['model']==name and r['seed']=='0')
    return load_checkpoint(row['checkpoint'])
def save(fig,name):
    fig.savefig(out/(name+'.pdf'),bbox_inches='tight');plt.close(fig)
with torch.inference_mode():
    cnn,p=model('resnet18_cbam');_,_,test,_=get_loaders(dict(p['cfg'],num_workers=0))
    x,y=next(iter(test));x=x[:1].to(device)
    mean,std,_=STATS['cifar10'];rgb=(x[0].cpu().permute(1,2,0)*torch.tensor(std)+torch.tensor(mean)).clamp(0,1)
    cb=cnn.layer2[-1].cbam;data={}
    def capture(module,args,output):data.update(before=args[0],after=output)
    hook=cb.register_forward_hook(capture);pred=cnn(x).argmax(1).item();hook.remove()
    before,after=data['before'],data['after']
    weights=(cb.mlp(before.mean((2,3),keepdim=True))+cb.mlp(before.amax((2,3),keepdim=True))).sigmoid()
    gated=before*weights;sp=cb.spatial(torch.cat((gated.amax(1,keepdim=True),gated.mean(1,keepdim=True)),1)).sigmoid()
    torch.testing.assert_close(gated*sp,after)
    a,b=(t[0].square().mean(0).sqrt().cpu() for t in (before,after));limit=max(a.max(),b.max()).item()
    fig,axes=plt.subplots(1,4,figsize=(9,2.5),layout='constrained')
    axes[0].imshow(rgb);axes[0].set_title('Test image 0')
    for ax,t,title in zip(axes[1:3],(a,b),('Input RMS','Output RMS')): im=ax.imshow(t,vmin=0,vmax=limit,cmap='magma');ax.set_title(title)
    fig.colorbar(im,ax=list(axes[1:3]),shrink=.65);im=axes[3].imshow(sp[0,0].cpu(),vmin=0,vmax=1);axes[3].set_title('Spatial gate');fig.colorbar(im,ax=axes[3],shrink=.65)
    for ax in axes:ax.axis('off')
    save(fig,'cbam_features');fig,ax=plt.subplots(figsize=(7,2.4),layout='constrained');ax.bar(range(weights.shape[1]),weights.flatten().cpu());ax.set(xlabel='Channel index',ylabel='Sigmoid weight',ylim=(0,1));save(fig,'cbam_channels')
    vit,_=model('vit_tiny_scratch');tokens={};hooks=[vit.blocks[i].register_forward_hook(lambda m,a,o,i=i:tokens.update({i:o})) for i in (0,5,11)]
    vpred=vit(x).argmax(1).item()
    for h in hooks:h.remove()
    maps=[tokens[i][0,vit.num_prefix_tokens:].square().mean(-1).sqrt().reshape(vit.patch_embed.grid_size).cpu() for i in (0,5,11)]
    fig,axes=plt.subplots(1,4,figsize=(9,2.5),layout='constrained');axes[0].imshow(rgb);axes[0].set_title('Test image 0')
    limit=max(t.max().item() for t in maps)
    for ax,t,i in zip(axes[1:],maps,(1,6,12)):im=ax.imshow(t,vmin=0,vmax=limit,cmap='magma');ax.set_title(f'Block {i}: token RMS')
    fig.colorbar(im,ax=list(axes[1:]),shrink=.65)
    for ax in axes:ax.axis('off')
    save(fig,'vit_features');print('Label/predictions',y[0].item(),pred,vpred,'shapes',before.shape,tokens[11].shape,'spatial range',sp.min().item(),sp.max().item())
