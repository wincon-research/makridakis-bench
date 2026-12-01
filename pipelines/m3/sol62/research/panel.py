import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from local import local_core
from collections import defaultdict
PANEL_NAMES=('peer_transfer','peer_factor','peer_weak','peer_delta','peer_near','copied')
CORE=(4,5,7,15,19,22,23,29,37)
def rr(x):
 return (x-x.mean(-1,keepdims=True))/np.maximum(np.std(x,axis=-1,keepdims=True),1e-6)
def norm(x):
 return x/np.maximum(1e-8,np.linalg.norm(x,axis=-1,keepdims=True))
def raw_bestmatch(ys,loc,idx,h,m):
 # Close affine/subsequence matches only. Weight is derived from the observed overlap,
 # not inferred from metadata or any individual series identifier.
 p=np.zeros((len(ys),h)); w=np.zeros_like(p)
 allraw=[y for y in ys]
 lens=sorted(set([max(9,min(18,len(y))) for y in ys if len(y)>=9]))+[22,28,36,44]
 lens=sorted(set(lens),reverse=True)
 for L in lens:
  if L>max(map(len,ys)):continue
  aq=[j for j,y in enumerate(ys) if len(y)>=L and np.sum(w[j])<.95*h]
  if not len(aq):continue
  keys=[]; win=[]
  for i,y in enumerate(ys):
   if len(y)<=L:continue
   ww=sliding_window_view(y,L)[:-1]
   # Remove constant windows and those dominated by an isolated spike.
   a=np.std(ww,axis=1)>1e-8
   win.extend(ww[a]); keys.extend([(i,L+j) for j in np.flatnonzero(a)])
  if not len(keys):continue
  keys=np.array(keys); win=np.array(win)
  dx=np.diff(win,axis=1)
  nd=norm(dx).astype('f')
  for ss in range(0,len(aq),64):
   jj=np.array(aq[ss:ss+64]);q=np.array([ys[j][-L:] for j in jj]); dq=np.diff(q,axis=1)
   ndq=norm(dq).astype('f')
   sim=ndq@nd.T
   sim[jj[:,None]==keys[:,0]]=0
   jjmax=np.flatnonzero(sim.max(1)>(.997 if L>=18 else .9999))
   for j0 in jjmax:
    i=jj[j0]; yy=q[j0]; record=ys[i]
    top=np.argpartition(sim[j0],-min(8,sim.shape[1]))[-min(8,sim.shape[1]):]
    for k in top:
     sim0=sim[j0,k]
     if sim0<(.997 if L>=18 else .9999):continue
     j,e=keys[k]
     dt=len(ys[j])-e
     L2=min(len(record),e,max(40,L))
     xx=ys[j][e-L2:e]; yy=record[-L2:]
     nfit=np.dot(xx-xx.mean(),yy-yy.mean())/(np.sum((xx-xx.mean())**2)+1e-12)
     if nfit<=0:continue
     b=yy.mean()-nfit*xx.mean()
     fit=xx*nfit+b
     mse=np.sqrt(np.mean((fit-yy)**2))
     amp=np.std(yy)+1e-6; re=mse/amp
     dre=np.linalg.norm(np.diff(fit-yy))/(np.linalg.norm(np.diff(yy))+1e-10)
     nzc=np.sum(np.abs(np.diff(yy))>np.mean(np.abs(np.diff(yy)))*.2)
     if re>.055 or dre>.074 or nzc<L2*.45:continue
     # Focus on exact/near-exact affine aliases, preferably with long overlaps.
     trust=np.clip(1.08-max(re*5,dre*3)-max(0,22-L2)*.019,.0,.995)
     future=np.concatenate([ys[j][e:e+h],loc[j]])[:h]*nfit+b
     aa=np.maximum(1e-10,future)
     wh=np.full(h,trust)
     if dt<h:
      wh[dt:]*=.45*np.exp(-.075*np.arange(h-dt))
     new=wh>w[i]
     p[i,new]=aa[new];w[i,new]=wh[new]
 return p,w
def aligned(ys,h,m,cats,loc):
 n=len(ys); logx=[np.log(np.maximum(y,1e-8)) for y in ys]
 pp=np.zeros((n,5,h))
 for i in range(n):
  pp[i]=loc[i]
 if n<4:return pp
 # Ensembles of aligned series estimated from several temporal scales.
 lans=[8,14,24,36] if m<=1 else [max(8,m+2),max(14,m*2),max(24,m*3),max(36,m*4)]
 lens=np.array([len(y) for y in ys]); lens0=lens.copy()
 sim=np.zeros((n,n)); nmat=0.*sim; sclmat=0.*sim
 for L in sorted(set(lans)):
  jj=np.where(lens>=L)[0]
  if len(jj)<4:continue
  x=np.array([logx[j][-L:] for j in jj])
  dx=np.diff(x,axis=1)
  z=rr(x); d=rr(dx)
  lcx=(z@z.T)/L;dcx=(d@d.T)/(L-1)
  xz=np.diff(x,n=2,axis=1); z2=rr(xz); dd=(z2@z2.T)/(L-2)
  noise=np.std(dx,axis=1)
  ar=.42*lcx+.44*dcx+.14*dd-.08*np.abs(np.log((.01+noise[:,None])/(.01+noise[None,:])))
  # Longer overlaps are more diagnostic than short similar stretches.
  val=(.65+.015*min(28,L))
  ix=np.ix_(jj,jj); sim[ix]+=val*ar;nmat[ix]+=val
 sim/=np.maximum(.001,nmat)
 sim=sim-.095*(cats[:,None]!=cats[None,:])-.060*np.abs(np.log(lens[:,None]/lens[None,:]))
 np.fill_diagonal(sim,-5)
 floc=[np.log(np.maximum(p,1e-8)) for p in loc]
 for i,xx in enumerate(logx):
  o=np.argpartition(sim[i],-min(20,n))[-min(20,n):]
  o=o[np.argsort(sim[i,o])[::-1]]; o=o[sim[i,o]>.17]
  if len(o)==0:continue
  L=min(len(xx),*(len(logx[j]) for j in o))
  if L<7:continue
  W=np.exp((sim[i,o]-np.max(sim[i,o]))*8)
  ww=W/W.sum()
  s=max(8,min(L,max(20,2*m)))
  ref=xx[-L:]; dd=np.diff(ref[-s:])
  scb=max(.002,np.std(dd));noise=max(.002,np.std(np.diff(ref)))
  rat=np.array([np.clip(scb/max(.002,np.std(np.diff(logx[j][-s:]))),.29,3.4) for j in o])
  yys=np.stack([logx[j][-L:] for j in o])
  beta=np.clip(np.sum((ref[-s:]-ref[-s:].mean())*(yys[:,-s:]-yys[:,-s:].mean(axis=1,keepdims=True)),axis=1)/(np.sum((yys[:,-s:]-yys[:,-s:].mean(axis=1,keepdims=True))**2,axis=1)+1e-8),.05,5)
  rat=.48*rat+.52*beta
  ym=np.mean(yys[:,-min(L,max(3,m//2)):],axis=1)
  yp=np.stack([floc[j] for j in o]); yps=(yp-ym[:,None])*rat[:,None]
  ys0=(yys-ym[:,None])*rat[:,None]
  tr0=(ys0.T@ww)
  off=ref[-min(3,L):].mean()-tr0[-min(3,L):].mean()
  resi=ref-tr0
  wres=min(L,max(3,m//2, h//3))
  sg1=np.mean(resi[-wres:])
  sg2=np.mean(resi[-min(L,max(6,m,h)):])
  ss=np.average(sim[i,o],weights=ww)
  stren=np.clip((ss-.33)*1.15,.05,.74)
  lnloc=floc[i]
  tr=yps.T@ww
  t=np.arange(h)+1
  mean_res=.72*sg1+.28*sg2
  pp[i,0]=np.exp((1-stren)*lnloc+stren*(tr+mean_res))
  # Extract a latent continuation and a local residual continuation.
  _,_,_,lfc1,scl1,_,*_=local_core(np.exp(tr0),h,m)
  _,_,_,lfc2,scl2,_,*_=local_core(np.exp(resi-resi.mean()),h,m)
  pal=np.mean(lfc1[list(CORE)],axis=0)+np.log(scl1)
  pac=np.mean(lfc2[list(CORE)],axis=0)+np.log(scl2)+resi.mean()
  scale=np.clip(1-np.std(np.diff(resi))/(noise+1e-6),.05,.85)
  pp[i,1]=np.exp((1-stren)*lnloc+stren*(pal+(1-scale)*pac+scale*mean_res))
  pp[i,2]=np.exp(.75*lnloc+.25*(tr+mean_res))
  trend=(tr-tr[0])
  mytrend=lnloc-lnloc[0]
  pp[i,3]=np.exp(lnloc+(trend-mytrend)*stren*.85)
  ctop=sim[i,o[0]]
  oth=np.clip((ctop-.75)*2.7,0,.65)
  ar=yps[0]+np.mean(ref[-wres:]-(ys0[0,-wres:]))
  pp[i,4]=np.exp((1-oth)*lnloc+oth*ar)
 return pp
def predict_panel(rs,base=None,localonly=False):
 nf=len(rs); maxh=max(r['horizon'] for r in rs); pred=np.full((nf,6,maxh),np.nan)
 weights=np.zeros((nf,maxh)); repl=np.full((nf,maxh),np.nan)
 groups=defaultdict(list)
 for i,r in enumerate(rs):
  h=r['horizon']; m=r['season_length'];y=np.asarray(r['y'],dtype=float)
  if base is None:
   _,_,_,b,a,pos,*_=local_core(y,h,m)
   fc=a*(np.exp(b[list(CORE)].mean(0)) if pos else np.sinh(b[list(CORE)].mean(0)))
  else:fc=np.array(base[i])[:h]
  pred[i,:,:h]=fc[None,:]
  if np.min(y)>0:
   groups[(r['frequency'],h,m)].append((i,str(r['category']),y,fc))
 for (_,h,m),items in groups.items():
  ii,c,ys,loc=zip(*items); jj=list(ii)
  if not localonly:
   p=aligned(ys,h,m,np.array(c),loc);pred[jj,:5,:h]=p
  p,w=raw_bestmatch(ys,loc,jj,h,m)
  pred[jj,5,:h]=np.exp(np.log(np.maximum(1e-10,p))*w+np.log(np.maximum(1e-10,np.array(loc)))*(1-w))
  weights[jj,:h]=w;repl[jj,:h]=p
 return pred,weights,repl
if __name__=='__main__':
 import sys
 from common import *
 rs=read()
 for f in map(int,sys.argv[1].split(',')):
  pre=[dict(r,y=split(r,f)[0]) for r in rs]
  mix=np.load(OUT/f'mixloc_{f}.npy') if (OUT/f'mixloc_{f}.npy').is_file() else None
  p,w,rep=predict_panel(pre,mix)
  for j,s in enumerate(PANEL_NAMES):
   pred=p[:,j,:]; np.save(OUT/f'{s}_{f}.npy',pred)
   if f: print(f,s,report(pred,truth(rs,f),rs),flush=True)
  np.save(OUT/f'alias_w_{f}.npy',w)
  np.save(OUT/f'alias_p_{f}.npy',rep)
  print('aliases',f,(w[:,0]>.05).sum(),(w[:,0]>.85).sum(),flush=True)
