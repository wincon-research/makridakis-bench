import argparse,os,json
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1';os.environ['NUMBA_NUM_THREADS']='2'
from data import read
from features import Features
import neural
from aggregate import fitagg,adjust
import torch
ROOT=os.path.dirname(os.path.abspath(__file__))
def forecast(d):
 from serve import run
 return run(d)
def main():
 a=argparse.ArgumentParser();a.add_argument('--input',required=True);a.add_argument('--output',required=True);p=a.parse_args()
 torch.set_num_threads(1);torch.set_float32_matmul_precision('high')
 d=read(p.input);z=forecast(d)
 with open(p.output,'w') as f:
  f.write('origin_id,series_id,step,prediction\n')
  for s,v in zip(d.df.series_id,z):
   f.writelines('%s,%s,%d,%.7f\n'%(d.task['origin_id'],s,k+1,vk) for k,vk in enumerate(v))
if __name__=='__main__':
 try:main()
 except torch.OutOfMemoryError:
  # Clean, deterministic CPU replay if the accelerator is occupied.
  import sys
  if os.environ.get('CUDA_VISIBLE_DEVICES')=='':raise
  os.environ['CUDA_VISIBLE_DEVICES']=''
  os.execv(sys.executable,[sys.executable]+sys.argv)
