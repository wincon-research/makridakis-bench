import argparse, json, os, numpy as np, torch, warnings
warnings.filterwarnings('ignore')
import models as M, gl
ap=argparse.ArgumentParser(); ap.add_argument('--input',default='/task'); ap.add_argument('--out',default='/work/artifacts'); ap.add_argument('--seeds',type=int,default=8); ap.add_argument('--epochs',type=int,default=40)
a=ap.parse_args(); os.makedirs(a.out,exist_ok=True)
recs=[json.loads(l) for l in open(os.path.join(a.input,'train.jsonl')) if l.strip()]
ys=[np.asarray(r['y'],float) for r in recs]; ms=[int(r.get('season_length') or 1) for r in recs]
for ds,name in ((True,'nnd'),(False,'nnr')):
    X,Y,Mk=gl.windows(ys,ms,deseas=ds)
    nets=gl.train_nn(X,Y,Mk,seeds=a.seeds,epochs=a.epochs)
    torch.save([{k:v.cpu() for k,v in n.state_dict().items()} for n in nets],os.path.join(a.out,name+'.pt'))
    if ds:
        for s in range(3):
            mdl=gl.train_lgb(X,Y,Mk,seed=s); mdl.booster_.save_model(os.path.join(a.out,'lgbd_%d.txt'%s))
print('done')
