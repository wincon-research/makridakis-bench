import numpy as np
from statmod import make
from ensemble import mix_log

def core(d,ix,cfg,root,with_denom=False):
    yy,ns,hh,mm,ff,cc=d
    F,P,Y,ref,D=make(*d,ix,np.zeros(len(ix),np.int32))
    f=ff[ix]; n=ns[ix]; h=hh[ix]; m=mm[ix]; c=cc[ix]
    del Y
    nns={}; tbs={}; mms={}
    if cfg.get('neural') or cfg.get('meta') or cfg.get('hits') or cfg.get('season'):
        import torch
        import neural
        neural.configure()
        device='cuda' if torch.cuda.is_available() else 'cpu'
        if cfg.get('neural') or cfg.get('hits') or cfg.get('season'):
            nd=neural.Data((np.ascontiguousarray(yy[:,-640:]),ns,hh,mm,ff,cc),device)
            ti=torch.as_tensor(ix,device=device)
            for k in list(cfg.get('neural',{}))+list(cfg.get('hits',[])):
                fn=root/(k+'.pt')
                if not fn.exists():continue
                if k in cfg.get('hits',[]):
                    from hits import load_model
                    net=load_model(fn,device)
                else:
                    net=neural.load_net(fn,device)
                p=neural.infer(net,nd,ids=ti,bs=1536 if device=='cuda' else 256)
                if k in cfg.get('hits',[]):
                    mms['hits']=np.log(np.maximum(p,1e-15)/ref[:,None])
                else:
                    nns[k]=np.log(np.maximum(p,1e-15)/ref[:,None])
                del net
            if cfg.get('season'):
                from seasonnet import load_model
                tag=cfg['season']
                fn=root/(tag+'.pt')
                if fn.exists():
                    net=load_model(fn,device)
                    si=np.flatnonzero((f==1)|(f==2))
                    if len(si):
                        pi=neural.infer(net,nd,ids=torch.as_tensor(ix[si],device=device),bs=1536 if device=='cuda' else 256)
                        mms['_season_special']=si,pi
                    del net
            del nd
        if cfg.get('meta'):
            from bankmeta import inference
            for tag,fn in cfg['meta'].items():
                if (root/fn).exists():mms[tag]=inference(root/fn,F,P,h,m,D,ref,device,d,ix)
    if cfg.get('trees'):
        import tab
        for name,tag in cfg['trees'].items():
            models=tab.load_models(root,tag)
            if models:tbs[name]=tab.predictions(models,F,P,h,m,f)
    p=np.exp(np.clip(mix_log(F,P,f,n,c,mms,tbs,nns,cfg,h),-7,7))*ref[:,None]
    if '_season_special' in mms:
        si,pi=mms['_season_special']
        w=(cfg.get('season_weight',.16)*np.clip(1.4*F[si,14],.10,1.))[:,None]
        p[si]=(1-w)*p[si]+w*pi
    return (p,D) if with_denom else p
