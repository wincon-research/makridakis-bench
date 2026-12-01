import numpy as np
from local import decomp,seasonal
from season2 import smoothseason
def annual_set(y,s,h):
 y=np.array(y,float);n=len(y);z,t,idx,e=decomp(y,s)
 ss,fac,sig=seasonal(z,t,idx,e,s,2.6)
 ss0=smoothseason(y,s,h)['phase_mix']
 x=z-ss[idx];u=np.arange(1,h+1);tt=(t-n+1)/s;U=u/s
 # Average sequential growth on the same months with robust endpoints.
 d=z[s:]-z[:-s];sd=max(.001,np.median(abs(d-np.median(d)))*1.48)
 dl=np.clip(d,np.quantile(d,.04)-.12*sd,np.quantile(d,.96)+.12*sd)
 def wavg(v,half):return np.average(v,weights=2**(np.arange(1-len(v),1)/(half*s)))
 gL=wavg(dl,3.5);gR=wavg(dl,.38);gM=wavg(dl,1.15)
 gd=[]
 for k in range(0,len(y)-s,s):
  a=n-k;prev=max(0,a-2*s);lg=a-s-prev;gd.append(np.log(y[a-lg:a].mean()/y[prev:a-s].mean()))
 gy=gd[0]
 # Relative serial signal of annual growth, and degree of local slowdown.
 err=np.std(dl[-min(len(dl),2*s):]);sig2=sig**2
 score=abs(gM)/(err+.08);stability=np.exp(-.90*abs(gM-gR)/(.18+abs(gM)))
 sh=(.25+.75*score/(.7+score))*(.55+.45*stability)
 out={};xlev=np.average(x[-s:]);lag=(-tt[-s:]).mean()
 for name,b,dec in [('damped',sh*(gR*.40+gM*.40+gL*.20),.6),
                    ('long',.40*gM+.60*gL,.20),
                    ('recent',.50*gR+.30*gy+.20*gM,.4),
                    ('const',0.,0.),
                    ('shrunk',sh*(gR*.45+gM*.30+.25*gL),1.)]:
  b=np.clip(b,-.9,1.4)
  p0=xlev+b*lag
  recent=x-b*tt;el=wavg(recent,.2)
  # current-year annual total is the slow baseline; adjust if the short level has recently broken away
  gap=el-p0;strength=min(.90,.32+.65*abs(gap)/(sig+.03))
  level=p0+strength*gap
  drift=b*(-np.expm1(-dec*U))/dec if dec>0 else b*U
  for form in ['log','add']:
   gr=drift if form=='log' else np.log(np.maximum(.25,1+drift))
   out['yr_'+name+'_'+form]=np.exp(level+gr+ss0-np.minimum(.55,.60*sig2))
 # year-specific damped naive rescaled to estimated new year
 ratio=(y[-s:].mean()/y[-2*s:-s].mean()) if n>=2*s else np.exp(gM)
 for a in [.0,.4,.8]:
  target=np.mean(y[-s:])*(np.clip(ratio,.25,3.)**a)
  pat=np.exp(ss0+np.clip(gR,-1.,1.)*U*.40-.6*sig2)
  out['yr_total_%g'%a]=target*pat/np.mean(pat[:min(h,s)])*np.exp(-.65*min(.55,sig2))
 return out
