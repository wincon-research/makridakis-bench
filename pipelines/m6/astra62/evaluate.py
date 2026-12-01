import numpy as np
def balance(x):
    x=x.clip(.001,.999)
    for _ in range(7):
        x=x/np.nanmean(x,axis=-2,keepdims=True)*.2
        x=x/np.sum(x,-1,keepdims=True)
    return x
def rps(x,y): return np.nanmean(((x.cumsum(-1)-(y[...,None]<=np.arange(5)))**2).mean(-1)[np.isfinite(y)])
def rps_report(extra={}):
    z=np.load('/tmp/data.npz');ts=z['ts'];Y=z['Y']; b=z['B'];tree=np.load('/tmp/tree.npy');net=np.load('/tmp/net.npy')
    A=np.isfinite(z['X'][...,0]); pp=lambda p:np.where(A[...,None],p,np.nan)
    dic={'unif':np.full_like(net[0],.2),'hist':b[:,1],'mc':b[:,0],'prior':b.mean(1),**{'tree'+str(i):tree[i] for i in range(3)},**{'net'+str(i):net[i] for i in range(3)},'ens':.25*tree[1]+.25*net[1]+.5*b.mean(1),**extra}
    for k,p in dic.items():
        p=balance(pp(p));sv=[]
        for l,h in [(480,690),(690,900),(900,1080),(1080,1240),(480,1240)]:
            v=(ts>=l)&(ts<h);sv.append(rps(p[v],Y[v]))
        print(k, np.round(sv,6))
if __name__=='__main__':rps_report()
