import glob,numpy as np,os,json
from evalmodels import get,evaluate
from data import cached
from combo import knnmerge
from scipy.optimize import minimize
groups=['YEARLY','MONTHLY','QUARTERLY','WEEKLY','DAILY','HOURLY']
def candidates(g):
    files=glob.glob('/tmp/research/'+g+'_*.npy');res={}
    for f in sorted(files):
        tag=os.path.basename(f)[:-4]
        if 'expert' in tag:
            ex=np.load(f);res.update({'expert'+str(j):ex[:,j] for j in [0,1,2,3,8,9,11,13,14,15]})
            res['last']=ex[:,12]
        elif '_classic_' in tag:res[tag.split('_',1)[1]]=np.load(f)
        elif 'baseline' in tag:res['baseline']=np.load(f)
        elif 'naive' not in tag:
            fname='models/'+tag+('.txt' if ('_tab' in tag or '_boost' in tag) else '.pt')
            if os.path.isfile(fname):res[fname]=np.load(f)
    ns={}
    for f in glob.glob('/tmp/research/'+g+'_knn*.npz'):
        z=np.load(f);ns[int(f.split('_knn')[-1][:-4])]=(z['pr'],z['cf'])
    pr,gate,pex=knnmerge(ns,g);res['knn']=pr
    return res,gate,pex
def solve(P,y,sc,reg=.002):
    import torch
    device='cuda' if torch.cuda.is_available() else 'cpu'
    # translation and scaling to stabilize gradient
    sc=np.where(sc>0,sc,np.inf)
    z=torch.tensor(np.ascontiguousarray(P),dtype=torch.float32,device=device);tar=torch.tensor(y,dtype=torch.float32,device=device);asc=torch.tensor(1/sc,dtype=torch.float32,device=device)[:,None]
    def objective(w):
        w=torch.tensor(w,device=device,dtype=torch.float32,requires_grad=True)
        pred=(w@z.view(len(w),-1)).view(tar.shape)
        err=(pred-tar).abs();sm=(200*err/(pred.abs()+tar.abs()).clamp_min(1e-9)).mean()/14.0;ma=(err*asc).mean()/1.93
        loss=.5*sm+.5*ma+reg*w.square().sum();loss.backward();return loss.item(),w.grad.cpu().numpy().astype('float64')
    m=len(P)
    result=minimize(objective,np.full(m,1/m),method='SLSQP',jac=True,bounds=[(0,1)]*m,constraints=[dict(type='eq',fun=lambda w:w.sum()-1,jac=lambda w:np.ones(m))],options=dict(ftol=3e-8,maxiter=90))
    w=result.x.clip(0,1);w[w<.012]=0;w/=sum(w);return w
def allweights():
 agg=[]
 W={}
 for g in groups:
    res,gate,pex=candidates(g);names=list(res);Y,sc=get(g);n=len(Y)
    P=np.stack(list(res.values())).astype('float32');P=P*(1-gate)+pex*gate
    from analogs import overlay
    from cross import crossgate
    qa='/tmp/research/'+g+'_analog.npz';z=np.load(qa)
    P=overlay(P,z['pr'],z['cf'],z['det'],g)
    qa='/tmp/research/'+g+'_cross.npz';usecross=os.path.isfile(qa)
    if usecross:
        z=np.load(qa);ii=z['idx'];wcr=crossgate(z['cf'],z['det'],g);P[:,ii]+=wcr*(z['pr']-P[:,ii])
    idx=np.random.RandomState(177).permutation(n);tr=idx[:n//2];te=idx[n//2:]
    w=solve(P[:,tr],Y[tr],sc[tr],reg=(.005 if n<5000 else .0018))
    # make sure that analogue gate is run even for zero unconditional weight
    w[-1]=max(1e-8,w[-1]);w/=w.sum()
    pr=np.einsum('m,mij->ij',w,P);v=evaluate(Y[te],pr[te],sc[te])
    naive=evaluate(Y[te],np.load('/tmp/research/'+g+'_naive.npy')[te],sc[te])
    print(g,'test',v.round(4),'base',naive.round(4),dict((nm,round(ww,3)) for nm,ww in zip(names,w) if ww))
    W[g]=dict((nm,float(ww)) for nm,ww in zip(names,w) if ww);W[g]["@analog"]=1;W[g]["@cross"]=int(usecross);agg.append((len(te),v,naive))
    np.save('/tmp/research/blendpred_'+g+'.npy',pr)
 va=sum(n*v for n,v,_ in agg);nb=sum(n*b for n,_,b in agg)
 print('OWA on heldout-series half (terminal horizon)',(va/nb).mean());json.dump(W,open('weights.json','w'),indent=1)
if __name__=='__main__':allweights()
