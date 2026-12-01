"""M5 forecast: LightGBM v2 recursive + seasonal blend; fallback v1/seasonal."""
import argparse, json, os, csv
import numpy as np
import pandas as pd

BLEND=0.95
SCALE=1.036  # global bias correction learned on chronological holdout (v2 mean 1.392 vs true 1.443)

def seasonal_preds(Y,H,nweeks=12):
    N,T=Y.shape
    out=np.zeros((N,H), dtype=np.float64)
    for s in range(1,H+1):
        p=T+s-1
        acc=np.zeros(N); cnt=0; k=1
        while cnt<nweeks:
            idx=p-7*k; k+=1
            if idx<0: break
            if idx>=T: continue
            acc+=Y[:,idx]; cnt+=1
        if cnt==0:
            acc=Y[:,-min(28,T):].mean(axis=1)
            out[:,s-1]=acc
        else:
            out[:,s-1]=acc/cnt
    return out

def _load(path):
    import lightgbm as lgb
    if os.path.exists(path): return lgb.Booster(model_file=path)
    base=os.path.dirname(os.path.abspath(__file__))
    alt=os.path.join(base, os.path.basename(path))
    if os.path.exists(alt): return lgb.Booster(model_file=alt)
    return None

def lgb_predict_v2(Y, metas, cal, prices, H, model):
    N,T=Y.shape
    stores=np.array([m['store_id'] for m in metas])
    items_arr=np.array([m['item_id'] for m in metas])
    u_store={v:k for k,v in enumerate(sorted(set(stores)))}
    u_state={v:k for k,v in enumerate(sorted(set([m['state_id'] for m in metas])))}
    u_cat={v:k for k,v in enumerate(sorted(set([m['cat_id'] for m in metas])))}
    u_dept={v:k for k,v in enumerate(sorted(set([m['dept_id'] for m in metas])))}
    u_item={v:k for k,v in enumerate(sorted(set(items_arr)))}
    store_enc=np.array([u_store[s] for s in stores],dtype=np.int16)
    state_enc=np.array([u_state[m['state_id']] for m in metas],dtype=np.int16)
    cat_enc=np.array([u_cat[m['cat_id']] for m in metas],dtype=np.int16)
    dept_enc=np.array([u_dept[m['dept_id']] for m in metas],dtype=np.int16)
    item_enc=np.array([u_item[v] for v in items_arr],dtype=np.int32)
    total_needed=T+H
    wday=cal['wday'].values[:total_needed].astype(np.int16)
    month=cal['month'].values[:total_needed].astype(np.int16)
    year=(cal['year'].values[:total_needed]-2011).astype(np.int16)
    has_event=(((cal['event_name_1'].fillna('')!='')|(cal['event_name_2'].fillna('')!='')).values[:total_needed]).astype(np.int8)
    et1_raw=cal['event_type_1'].fillna('None').values[:total_needed]
    et2_raw=cal['event_type_2'].fillna('None').values[:total_needed]
    # must match training encoding: sorted unique of first 1941? For replay with different lengths, compute on available cal slice? Training used full 1941 uniques. Use same logic on total_needed slice - should match if same cal. For safety, use fixed mapping from training? Training uniques: et1 in ['Cultural','National','Religious','Sporting','None']? Let's compute dynamically but ensure consistent with model (model treats as categorical int, so any consistent mapping works as long as same as training? Training mapping was sorted unique of 1941 slice. Our total_needed slice includes future which may have same types. Should be same set. Use sorted unique of total_needed - likely same.
    # To be deterministic, build mapping from known values if possible: use sorted unique of cal's first total_needed.
    u_et1={v:k for k,v in enumerate(sorted(set(et1_raw)))}
    u_et2={v:k for k,v in enumerate(sorted(set(et2_raw)))}
    # But training mapping may differ if future introduces new type? Future types are National, Sporting, Religious, Cultural - all seen in training. So ok. However to exactly match training, we should use training's mapping: training et1 uniques sorted: let's hardcode from observed? Observed et1 types: Sporting, Cultural, National, Religious + None. Sorted: ['Cultural','National','None','Religious','Sporting']? Need to verify. Safer to recompute mapping from full calendar (all rows) which includes all types, same as training's 1941 slice (which already includes all types? Training 1941 includes all except maybe? It includes all). Using full calendar uniques is stable.
    # Use full calendar uniques for mapping:
    full_et1=cal['event_type_1'].fillna('None').values
    full_et2=cal['event_type_2'].fillna('None').values
    u_et1={v:k for k,v in enumerate(sorted(set(full_et1)))}
    u_et2={v:k for k,v in enumerate(sorted(set(full_et2)))}
    et1_enc=np.array([u_et1[v] for v in et1_raw],dtype=np.int8)
    et2_enc=np.array([u_et2[v] for v in et2_raw],dtype=np.int8)
    weekend_raw=cal['weekday'].values[:total_needed]
    weekend=np.array([1 if w in ('Saturday','Sunday') else 0 for w in weekend_raw],dtype=np.int8)
    snapCA=cal['snap_CA'].values[:total_needed].astype(np.int8)
    snapTX=cal['snap_TX'].values[:total_needed].astype(np.int8)
    snapWI=cal['snap_WI'].values[:total_needed].astype(np.int8)
    snap_mat=np.zeros((N,total_needed),dtype=np.int8)
    for i,m in enumerate(metas):
        s=m['state_id']
        if s=='state_0000': snap_mat[i]=snapCA
        elif s=='state_0001': snap_mat[i]=snapTX
        else: snap_mat[i]=snapWI
    wm_list=cal['wm_yr_wk'].values[:total_needed]
    pdict={}
    for s,i,w,p in zip(prices['store_id'].values, prices['item_id'].values, prices['wm_yr_wk'].values, prices['sell_price'].values):
        pdict[(s,i,int(w))]=float(p)
    P=np.zeros((N,total_needed),dtype=np.float32)
    from collections import defaultdict
    wm_to_days=defaultdict(list)
    for d,wm in enumerate(wm_list): wm_to_days[int(wm)].append(d)
    for wm,days in wm_to_days.items():
        col=np.array([pdict.get((st,it,wm),0.0) for st,it in zip(stores,items_arr)],dtype=np.float32)
        for d in days: P[:,d]=col
    feats=['lag7','lag14','lag21','lag28','lag35','roll7_lag7','roll28_lag7','roll7_lag28','roll28_lag28','price','price_chg7','price_rel4w','wday','month','year','has_event','et1','et2','weekend','snap','store_enc','state_enc','cat_enc','dept_enc','item_enc','d']
    Yext=np.zeros((N,total_needed),dtype=np.float64)
    Yext[:,:T]=Y.astype(np.float64)
    best_iter=model.best_iteration if hasattr(model,'best_iteration') else None
    for step in range(H):
        d=T+step
        def lag(L): return Yext[:,d-L] if d-L>=0 else np.zeros(N)
        lag7=lag(7); lag14=lag(14); lag21=lag(21); lag28=lag(28); lag35=lag(35)
        def roll(lagL, win):
            hi=d-lagL+1; lo=max(hi-win,0)
            seg=Yext[:,lo:hi]
            return seg.mean(axis=1) if seg.shape[1]>0 else np.zeros(N)
        r7_7=roll(7,7); r28_7=roll(7,28); r7_28=roll(28,7); r28_28=roll(28,28)
        price=P[:,d]; pp=P[:,d-7] if d-7>=0 else price
        with np.errstate(divide='ignore',invalid='ignore'):
            chg=np.where(pp>0,(price-pp)/pp,0)
        lo=max(0,d-28); hi=d
        pm=P[:,lo:hi].mean(axis=1) if hi>lo else price
        with np.errstate(divide='ignore',invalid='ignore'):
            rel=np.where(pm>0,price/pm-1,0)
        df=pd.DataFrame({'lag7':lag7,'lag14':lag14,'lag21':lag21,'lag28':lag28,'lag35':lag35,
            'roll7_lag7':r7_7,'roll28_lag7':r28_7,'roll7_lag28':r7_28,'roll28_lag28':r28_28,
            'price':price,'price_chg7':chg,'price_rel4w':rel,'wday':wday[d],'month':month[d],'year':year[d],
            'has_event':has_event[d],'et1':et1_enc[d],'et2':et2_enc[d],'weekend':weekend[d],'snap':snap_mat[:,d],
            'store_enc':store_enc,'state_enc':state_enc,'cat_enc':cat_enc,'dept_enc':dept_enc,'item_enc':item_enc,'d':d})
        df=df[feats]
        pred=model.predict(df, num_iteration=best_iter)
        Yext[:,d]=np.maximum(pred,0)
    return Yext[:,T:T+H]

def lgb_predict_v1(Y, metas, cal, prices, H, model):
    # v1 feature set fallback
    N,T=Y.shape
    stores=np.array([m['store_id'] for m in metas]); items_arr=np.array([m['item_id'] for m in metas])
    u_store={v:k for k,v in enumerate(sorted(set(stores)))}
    u_state={v:k for k,v in enumerate(sorted(set([m['state_id'] for m in metas])))}
    u_cat={v:k for k,v in enumerate(sorted(set([m['cat_id'] for m in metas])))}
    u_dept={v:k for k,v in enumerate(sorted(set([m['dept_id'] for m in metas])))}
    u_item={v:k for k,v in enumerate(sorted(set(items_arr)))}
    store_enc=np.array([u_store[s] for s in stores],dtype=np.int16)
    state_enc=np.array([u_state[m['state_id']] for m in metas],dtype=np.int16)
    cat_enc=np.array([u_cat[m['cat_id']] for m in metas],dtype=np.int16)
    dept_enc=np.array([u_dept[m['dept_id']] for m in metas],dtype=np.int16)
    item_enc=np.array([u_item[v] for v in items_arr],dtype=np.int32)
    total_needed=T+H
    wday=cal['wday'].values[:total_needed].astype(np.int16)
    month=cal['month'].values[:total_needed].astype(np.int16)
    year=(cal['year'].values[:total_needed]-2011).astype(np.int16)
    has_event=(((cal['event_name_1'].fillna('')!='')|(cal['event_name_2'].fillna('')!='')).values[:total_needed]).astype(np.int8)
    snapCA=cal['snap_CA'].values[:total_needed].astype(np.int8)
    snapTX=cal['snap_TX'].values[:total_needed].astype(np.int8)
    snapWI=cal['snap_WI'].values[:total_needed].astype(np.int8)
    snap_mat=np.zeros((N,total_needed),dtype=np.int8)
    for i,m in enumerate(metas):
        s=m['state_id']
        if s=='state_0000': snap_mat[i]=snapCA
        elif s=='state_0001': snap_mat[i]=snapTX
        else: snap_mat[i]=snapWI
    wm_list=cal['wm_yr_wk'].values[:total_needed]
    pdict={(s,i,int(w)):float(p) for s,i,w,p in zip(prices['store_id'].values, prices['item_id'].values, prices['wm_yr_wk'].values, prices['sell_price'].values)}
    P=np.zeros((N,total_needed),dtype=np.float32)
    from collections import defaultdict
    wm_to_days=defaultdict(list)
    for d,wm in enumerate(wm_list): wm_to_days[int(wm)].append(d)
    for wm,days in wm_to_days.items():
        col=np.array([pdict.get((st,it,wm),0.0) for st,it in zip(stores,items_arr)],dtype=np.float32)
        for d in days: P[:,d]=col
    feats=['lag7','lag14','lag21','lag28','lag35','roll7_lag7','roll28_lag7','roll7_lag28','roll28_lag28','price','price_chg7','wday','month','year','has_event','snap','store_enc','state_enc','cat_enc','dept_enc','item_enc','d']
    Yext=np.zeros((N,total_needed),dtype=np.float64)
    Yext[:,:T]=Y.astype(np.float64)
    best_iter=model.best_iteration if hasattr(model,'best_iteration') else None
    for step in range(H):
        d=T+step
        def lag(L): return Yext[:,d-L] if d-L>=0 else np.zeros(N)
        lag7=lag(7); lag14=lag(14); lag21=lag(21); lag28=lag(28); lag35=lag(35)
        def roll(lagL, win):
            hi=d-lagL+1; lo=max(hi-win,0)
            seg=Yext[:,lo:hi]
            return seg.mean(axis=1) if seg.shape[1]>0 else np.zeros(N)
        r7_7=roll(7,7); r28_7=roll(7,28); r7_28=roll(28,7); r28_28=roll(28,28)
        price=P[:,d]; pp=P[:,d-7] if d-7>=0 else price
        with np.errstate(divide='ignore',invalid='ignore'):
            chg=np.where(pp>0,(price-pp)/pp,0)
        df=pd.DataFrame({'lag7':lag7,'lag14':lag14,'lag21':lag21,'lag28':lag28,'lag35':lag35,
            'roll7_lag7':r7_7,'roll28_lag7':r28_7,'roll7_lag28':r7_28,'roll28_lag28':r28_28,
            'price':price,'price_chg7':chg,'wday':wday[d],'month':month[d],'year':year[d],
            'has_event':has_event[d],'snap':snap_mat[:,d],
            'store_enc':store_enc,'state_enc':state_enc,'cat_enc':cat_enc,'dept_enc':dept_enc,'item_enc':item_enc,'d':d})
        df=df[feats]
        pred=model.predict(df, num_iteration=best_iter)
        Yext[:,d]=np.maximum(pred,0)
    return Yext[:,T:T+H]

def main():
    import argparse
    ap=argparse.ArgumentParser()
    ap.add_argument('--input', required=True); ap.add_argument('--output', required=True)
    args=ap.parse_args()
    inp=args.input
    if os.path.isdir(inp):
        train_path=os.path.join(inp,'train.jsonl'); task_path=os.path.join(inp,'task.json')
        cal_path=os.path.join(inp,'calendar.csv'); price_path=os.path.join(inp,'sell_prices.csv')
    else:
        train_path=inp; task_path=os.path.join(os.path.dirname(inp),'task.json')
        cal_path=os.path.join(os.path.dirname(inp),'calendar.csv'); price_path=os.path.join(os.path.dirname(inp),'sell_prices.csv')
    origin_id='origin_0'
    if os.path.exists(task_path):
        try: origin_id=json.load(open(task_path)).get('origin_id',origin_id)
        except: pass
    ids=[]; Yl=[]; metas=[]; horizons=[]
    with open(train_path) as f:
        for line in f:
            line=line.strip()
            if not line: continue
            o=json.loads(line)
            ids.append(o['series_id']); Yl.append(o['y']); metas.append(o); horizons.append(int(o.get('horizon',28)))
    Y=np.array(Yl,dtype=np.float32)
    Hmax=max(horizons) if horizons else 28
    seas=seasonal_preds(Y,Hmax)
    lgb_pred=None
    try:
        cal=pd.read_csv(cal_path); prices=pd.read_csv(price_path)
        preds_list=[]
        for p in ['/work/lgb_v2_full.txt','/work/lgb_v2_final.txt']:
            m=_load(p)
            if m is None: continue
            try:
                pr=lgb_predict_v2(Y,metas,cal,prices,Hmax,m)
                preds_list.append(pr)
                print(f"used {p} mean={pr.mean():.4f}", flush=True)
            except Exception as e:
                print(f"failed {p}: {e}", flush=True)
                import traceback; traceback.print_exc()
                continue
        if len(preds_list)>0:
            import numpy as _np
            lgb_pred=sum(preds_list)/len(preds_list)
            print(f"ensembled {len(preds_list)} v2 models mean={lgb_pred.mean():.4f}", flush=True)
        else:
            for p in ['/work/lgb_full.txt','/work/lgb_final.txt']:
                m=_load(p)
                if m is None: continue
                try:
                    lgb_pred=lgb_predict_v1(Y,metas,cal,prices,Hmax,m)
                    print(f"used {p} mean={lgb_pred.mean():.4f}", flush=True)
                    break
                except Exception as e:
                    print(f"failed {p}: {e}", flush=True)
                    import traceback; traceback.print_exc()
                    continue
    except Exception as e:
        print(f"LGB failed: {e}", flush=True)
        lgb_pred=None
    if lgb_pred is not None:
        final=BLEND*lgb_pred*SCALE+(1-BLEND)*seas
    else:
        final=seas
    with open(args.output,'w',newline='') as fw:
        w=csv.writer(fw); w.writerow(['origin_id','series_id','step','prediction'])
        for i,sid in enumerate(ids):
            h=horizons[i]
            for s in range(1,h+1):
                w.writerow([origin_id,sid,s,f"{max(0.0,float(final[i,s-1])):.6f}"])
    print("done")

if __name__=='__main__': main()
