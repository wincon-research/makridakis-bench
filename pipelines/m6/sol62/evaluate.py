"""Training-only comparison of the baseline and deployed candidate.

Prerequisites (from /work):
  python features.py
  python statmodel.py --mode sim
  python trees.py --mode vol
  python neural.py --mode vol
Each generated validation cache is temporary and not used by forecast.py.
"""
import argparse, json
from pathlib import Path
import numpy as np
from baseline import load_packet, baseline
from validate import H, datesplits, report_prob, vol,base_probability,balance,rps
from active import trailing_probs
from ordinal_knn import cautious_update
from statecal import BLEND, moments, corrections,estimate
from policy import diversified_alloc

def portfolio_ir(d,ix,w):
    rr=np.nan_to_num(np.expm1(np.diff(d['logp'],axis=0)))
    dt=np.log1p(np.einsum('tn,thn->th',w,rr[ix[:,None]+np.arange(H)]))
    return np.array([q.sum()/q.std(ddof=1) for i in range(H) for q in [dt[i::H]]])
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--input',default='/task'); p.add_argument('--evaluation-cache',default='/tmp');a=p.parse_args()
    def load(name):return dict(np.load(Path(a.evaluation_cache)/name))
    d=load('panel0.npz')
    tree=load('tree_vol.npz'); nn=load('nn_vol.npz'); sim=load('sim.npz')
    ix=tree['ix']
    assert np.array_equal(ix,nn['ix']) and np.array_equal(ix,sim['ix'])
    task,px=load_packet(a.input)
    assert np.array_equal(d['dates'],px.index.to_numpy())
    pp,ww=map(np.stack,zip(*[baseline(px.iloc[:t+1]) for t in ix]))
    vv=vol(d,ix,'blend')
    base=base_probability(vv*0,vv)
    hist=sim['emp1100_0.2']
    ens0=.28*base+.30*hist+.23*tree['50']+.19*nn['10']
    mid=balance(.72*ens0+.28*trailing_probs(d,ix,base))
    mid=cautious_update(d,ix,base,hist,mid)
    z,y=moments(mid,hist,d,ix)
    model=np.stack([estimate(z,y,ix,t) for t in ix])
    final=balance(np.maximum(mid+BLEND*np.einsum('tnqk,tk->tnq',corrections(mid,hist,d,ix),model),1e-7))
    report_prob(d,ix,pp,'Exact baseline')
    report_prob(d,ix,ens0,'First ensemble')
    report_prob(d,ix,mid,'Current ensemble without state')
    report_prob(d,ix,final,'Current ensemble')
    wa=portfolio_ir(d,ix,ww); wb=portfolio_ir(d,ix,diversified_alloc(d,ix))
    print('Median information ratio over 20 complete replay paths:',np.median(wa),np.median(wb))
    # Resample contiguous periods to account for serially dependent validation losses.
    ds=rps(final,d['c'][ix])-rps(pp,d['c'][ix]); r=np.random.default_rng(8)
    for block in (20,60,100):
        i=(r.integers(0,len(ds),size=(2000,int(np.ceil(len(ds)/block)),1))+np.arange(block))%len(ds)
        err=ds[i.reshape(2000,-1)[:,:len(ds)]].mean(1)
        print('RPS paired delta block',block, 'interval',np.quantile(err,[.025,.975]))
if __name__=='__main__':main()
