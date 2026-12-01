import os,sys,math,random
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

class Net(nn.Module):
    def __init__(self, dim=58, width=48, conv=True):
        super().__init__()
        self.conv=conv
        if conv:
            self.phase=nn.Sequential(nn.Conv1d(8,24,3,padding=1,padding_mode='circular'),nn.SiLU(),nn.Conv1d(24,16,3,padding=1,padding_mode='circular'),nn.SiLU())
        self.encoder=nn.Sequential(nn.Linear(dim-22,width),nn.LayerNorm(width),nn.SiLU(),nn.Dropout(.15),nn.Linear(width,width),nn.SiLU())
        self.head=nn.Sequential(nn.Linear(width+22+(16 if conv else 0),width),nn.LayerNorm(width),nn.SiLU(),nn.Dropout(.12),nn.Linear(width,width),nn.SiLU(),nn.Dropout(.10),nn.Linear(width,1))
        nn.init.zeros_(self.head[-1].weight); nn.init.zeros_(self.head[-1].bias)
    def forward(self,x,q):
        b,h,k=x.shape
        u=self.encoder(x[:,:1,22:]).expand(-1,h,-1)
        v=[x[:,:,:22],u]
        if self.conv:
            g=self.phase(q.reshape(b,8,-1)).transpose(1,2)
            v.append(g[:,torch.arange(h,device=x.device) % g.shape[1]])
        return self.head(torch.cat(v,2)).squeeze(-1)

def train(d,seed=3781,run=0,epochs=70,predict_at=(),device='cuda',scheduler_epochs=None):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    torch.set_num_threads(1)
    raw=torch.as_tensor(d['x'],device=device); seq=torch.as_tensor(d['seq'],device=device)
    labels=torch.as_tensor(d['t'],device=device,dtype=torch.float32); sd=torch.as_tensor(d['sd'],device=device,dtype=torch.float32)
    mask=torch.as_tensor(d['mask'],device=device)
    _,cts=np.unique(d['ix'],return_counts=True); z=np.bincount(d['ix'])[d['ix']].astype('f')
    short=(d['x'][:,0,22]==0)
    ws=np.power(z,-.3)*np.where(short,2.0,1.)
    ws=torch.as_tensor(ws/ws.mean(),device=device,dtype=torch.float32)
    vx=torch.as_tensor(d['vx'],device=device); vs=torch.as_tensor(d['vseq'],device=device)
    dim=raw.shape[-1]; width=48 if run<2 else 72; conv=run!=1
    model=Net(dim,width,conv).to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.0018,weight_decay=.025,fused=device=='cuda')
    batch=128 if run<2 else 192
    outs={}
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=scheduler_epochs or epochs,eta_min=.00025)
    for e in range(epochs):
      model.train()
      ix=torch.randperm(len(raw),device=device)
      for ids in ix.split(batch):
        x=raw[ids]
        q=seq[ids]
        t=labels[ids]
        y=model(x,q)
        r=y-t
        if run==2:
            loss=(torch.sqrt(r.square()+.08**2))*sd[ids,None].pow(.45)
        else:
            loss=2*torch.tanh(torch.sqrt((r*sd[ids,None]).square()+.018**2)/2)/(sd[ids,None]+.035).pow(.45)
        w=mask[ids]*ws[ids,None]
        loss=(w*loss).sum()/w.sum() + (.004 if run<2 else .01)*torch.mean(y.square())
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(),1.5)
        optimizer.step()
      sch.step()
      if e+1 in predict_at:
        model.eval()
        with torch.no_grad(): pp=model(vx,vs).cpu().numpy()
        dp=np.clip(d['vb']+np.clip(pp,-5,5)*d['vsd'][:,None],-14,14)
        outs[e+1]=np.exp(dp)*d['vsc'][:,None]
    return model,outs,dict(dim=dim,width=width,conv=conv)

if __name__=='__main__':
 from val import panel,metrics,smape
 from collections import defaultdict
 offsets=[18,24,30,36,42,54,66]
 epochs=[5,12,24,42,65]
 results=defaultdict(list)
 for o in offsets:
    d=dict(np.load('data_%d.npz'%o))
    for j in range(3):
        model,ps,cfg=train(d,seed=330+44*j,run=j,epochs=max(epochs),predict_at=epochs)
        for ep,p in ps.items():
            results[j,ep].append(p)
        print(o,j,[round(np.mean(smape(d['vy'],p)),3) for p in ps.values()],flush=True)
    np.savez('gpu_val_partial.npz',**{f'nn{i}_{j}':np.row_stack(p) for (i,j),p in results.items()})
 V=panel(offsets); pp={}
 for (i,j),p in results.items():
    p=np.row_stack(p); pp[f'nn{i}_{j}']=p
    print(i,j,end=' '); metrics(V,p)
 np.savez('gpu_val.npz',**pp)
