import json, numpy as np, pandas as pd
def load(inp):
    ids=[];Y=[];meta=[]
    with open(f'{inp}/train.jsonl') as f:
        for l in f:
            d=json.loads(l); Y.append(np.asarray(d.pop('y'),dtype=np.float32)); ids.append(d['series_id']); meta.append(d)
    Y=np.stack(Y); meta=pd.DataFrame(meta)
    cal=pd.read_csv(f'{inp}/calendar.csv')
    return ids,Y,meta,cal
