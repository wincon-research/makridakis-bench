import numpy as np
from evaluate import rps,balance
def cal(pro,model,b):
    s=(pro+pro[...,::-1])/2;mod=model.clip(.012,1);mod/=mod.sum(-1,keepdims=True)
    return balance(pro*(mod/s.clip(.01,1))**b)
def run():
    a=np.load('/tmp/current.npz');v=np.load('/tmp/var.npz');z=np.load('/tmp/data.npz');Y=a['Y'];ts=a['ts'];base=a['p'];e=(ts>=480)&(ts+20<=ts[-1]);mask=np.isfinite(Y)[...,None]
    def rp(pp):
        p=balance(np.where(mask,pp,np.nan));return [round(rps(p[e],Y[e]),6) for l,h in [(480,690),(690,900),(900,1080),(1080,ts[-1]),(480,ts[-1])] for e in [(ts>=l)&(ts<h)]]
    print('base',rp(base));V=v['ridge'];T=v['tree']
    for nm,md in [('ridge',V),('tree',T),('blend',.54*V+.46*T)]:
        for b in (.20,.45,.8):
            print(nm,b,rp(cal(base,md,b)))
    fw=a['fw'][e];w=a['w'][e];cv=z['D'][e]*.94+.06*np.eye(100);vo=z['M'][e];cv=cv*vo[:,:,None]*vo[:,None,:];sd=lambda x:np.sqrt(np.einsum('ti,tij,tj->t',x,cv,x)).clip(1e-11)
    def wp(w):
        ret=np.log1p(np.einsum('tij,tj->ti',fw,w));return [round(q.mean()/q.std()*16,3) for l,h in [(480,690),(690,900),(900,1080),(1080,ts[-1]),(480,ts[-1])] for q in [ret[(ts[e]>=l)&(ts[e]<h)]]]
    da=np.load('/tmp/close.npz');cw=da['w'][e];K=list(da['keys']);print('basew',wp(w))
    for nm,kk in [('lag1',['4_1_all','16_1_shr','4_1_clean','16_1_clean']),('lag3',['4_3_all','16_3_shr','4_3_clean','16_3_clean']),('own',['4_own','16_own']),('all',K)]:
        u=sum(cw[:,K.index(k)]/sd(cw[:,K.index(k)])[:,None] for k in kk);u*= (sd(w)/sd(u))[:,None]
        for b in (.12,.24):
            wx=w+u*b;wx*=abs(w).sum(-1,keepdims=True)/abs(wx).sum(-1,keepdims=True);print(nm,b,wp(wx))
if __name__=='__main__':run()
