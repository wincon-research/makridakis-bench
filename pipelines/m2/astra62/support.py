import numpy as np
from short import short_adjust
def support(r,p):
 y=r['y'];n=len(y);s=r['season_length'];h=r['horizon'];a=p['ens4']
 if r['sector']=='pharmaceutical' and not r['descr'].startswith('Industry'):
  # Discount local seasonal/curve estimates fit to very few repetitions. Hand off to more local innovations after a mature history.
  age=n/s;thin=np.clip((3.65-age)/1.9,0.,1.)
  a=np.exp((1.-.77*thin)*np.log(a)+.77*thin*np.log(p['ens2']))
  if age>2.5:
   sh=.75*min(1.,(age-2.5)/1.5);a=a**(1-sh)*short_adjust(y,s,h,a)**sh
 return a
