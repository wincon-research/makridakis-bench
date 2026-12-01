from slowdown import slowing2
from quanttrack import quant_set
import numpy as np
def last(r,p):
 q=p['o1_2']
 if r['sector']=='paper':
  alt=quant_set(r['y'],r['season_length'],r['horizon'],q)['quant_2.6_grow'];q=q**.84*alt**.16
 else:q=slowing2(r,q)
 return q
