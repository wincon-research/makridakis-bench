import os,gc,pickle
import numpy as np
from data import grouping,gmat
from mix import temporal
ROOT=os.path.dirname(os.path.abspath(__file__))
def path(n):return os.path.join(ROOT,n)
class View:
 def __init__(self,f,cls):self.f=f;self.cls=cls
 def __getattr__(self,k):return getattr(self.f,k)
 def get(self,*args):return self.cls.get(self.f,*args)
def run(d):
 import torch
 from latent import LatentFeats,loadnet as loadlatent,parts as latentparts
 from pricesig import PriceFeats
 import retailnet,tilted,weektrees,pricetree,aggplus,lightgbm as lgb
 from selection import targets,tilt_adjust,mixture
 from dynagg import exposure
 from basket import stable,aggregate_basket
 from daily import profile,blend
 from inventory import smooth
 f=retailnet.RetailFeats(d);o=f.T
 af=f.af_np;mu=f.mu.cpu().numpy();Cal=f.cf.cpu().numpy();sm=smooth(af,1/125,1/40)
 r=retailnet.parts(f,o,retailnet.loadnet(path('retailfull.pt')))
 pf=View(f,PriceFeats);v=latentparts(pf,o,loadlatent(path('pricefull.pt')))
 t=tilted.parts(pf,o,tilted.loadnet(path('tiltfull.pt')))
 cap,c=weektrees.predict(View(f,LatentFeats),o,lgb.Booster(model_file=path('weekcap.txt')))
 cap=cap.repeat(7,axis=1)*c
 trees=[]
 for fn in ['dept_early.pkl','dept_full.pkl']:
  trees.append(pricetree.predict(pf,o,pricetree.loadmodels(path(fn))))
 tree=.44*trees[0]+.56*trees[1]
 del f,pf,trees;gc.collect();torch.cuda.empty_cache()
 goals=targets(d,o,af,mu,pickle.load(open(path('covercoeff.pkl'),'rb')))
 q0=.52*r[:,:,1]+.48*v[:,:,1];q=.82*tilt_adjust(q0,goals)+.18*q0
 R=.64*r[:,:,0]*q+.30*r[:,:,2]+.06*r[:,:,3];P=.84*v[:,:,0]*q+.16*v[:,:,2]
 N=.43*R+.32*P+.25*mixture(t,goals)
 L=.25*cap*q+.75*tree
 w=stable(d,o,mu,q,N)
 treeweight=(.09+.24*w)[:,None];p=(1-treeweight)*N+treeweight*L
 # Improve item/day shares at fixed store-department totals.
 g=grouping(d,[3,1]);G=gmat(g);S=G@p
 day=profile(d,o,sm,q,Cal);pp=blend(p,day,.56);p=pp*((S+.00001)/(G@pp+.00001))[g]
 # The macro trend regressor applies mainly to continuously traded items; supply-sensitive items
 # can instead contribute bottom-up price-informed forecasts to the macro level.
 PB=aggregate_basket(d,o,sm,mu,q,p,w)
 PD=exposure(d,o,af,sm,mu,q,kind=.86,moving=.4,lag=3)
 PS,_=aggplus.fitagg(d,o,opts=dict(half=790,extrap=.55,eventreg=.24,extra=.75),ex=(7,.68,1.,.75,.4))
 return temporal(p,.65*PB+.18*PD+.17*PS,g,.43,.72,.85)
