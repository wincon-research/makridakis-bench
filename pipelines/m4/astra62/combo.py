import numpy as np
def knnmerge(res,g):
    windows=sorted(res)
    pr=np.mean([res[L][0][:,0] for L in windows],axis=0)
    cf=res[windows[-1]][1][:,0]
    # Error of the fitted analogue in units of local first differences: confident affine matches override generic models.
    thr=.46 if g not in ('HOURLY','YEARLY') else (.12 if g=='HOURLY' else .11)
    strong=np.clip(1-(cf/thr)**1.6,0,1)
    exact=res[windows[-1]][0][:,1]
    if len(windows)>1:
        cl=res[windows[-2]][1][:,0];compare=cl/(cf+.000001)
        wg=np.clip((.8-compare)/.8,0.,.7)
        exact=exact*(1-wg[:,None])+res[windows[-2]][0][:,1]*wg[:,None]
        # also accept unambiguous slightly shorter matches that extend past a structural change
        a=np.clip(1-cl/(thr*.28),0,1)*.92
        j=a>strong
        strong[j]=a[j];exact[j]=res[windows[-2]][0][j,1]
    return pr,strong[:,None],exact
