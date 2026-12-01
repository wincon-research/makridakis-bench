"""Shared inference code: recursive forecasting from fitted artifacts."""
import json, os
import numpy as np
from forecast import FeatureBuilder, full_feature_matrix, predict_baseline, ART

def recursive_forecast(fb, predict_fn, H):
    N = fb.N
    P = np.zeros((N, H), dtype=np.float32)
    for h in range(H):
        d = fb.Tcur
        X = full_feature_matrix(fb, [d])
        yhat = np.maximum(predict_fn(X).astype(np.float32), 0.0)
        P[:, h] = yhat
        fb.append_preds(yhat)
    return P

def infer_forecast(D, art_dir=ART):
    with open(os.path.join(art_dir, 'ensemble.json')) as f:
        ens = json.load(f)
    import lightgbm as lgb
    H = D['H']
    preds = {}
    for name, spec in ens['models'].items():
        if spec['type'] == 'lgb':
            booster = lgb.Booster(model_file=os.path.join(art_dir, spec['file']))
            fb = FeatureBuilder(D['Y'], D['price_day'], D['cal'], D['codes'])
            preds[name] = recursive_forecast(fb, lambda X: booster.predict(X), H)
        elif spec['type'] == 'mlp':
            import torch
            from mlp import MLP
            ck = torch.load(os.path.join(art_dir, spec['file']), map_location='cpu', weights_only=False)
            model = MLP(ck['mu'].shape[0], ck['width'], ck['depth'])
            model.load_state_dict(ck['state']); model.eval()
            mu, sd = ck['mu'], ck['sd']
            dev = 'cuda' if torch.cuda.is_available() else 'cpu'
            model = model.to(dev)
            def predict_fn(Xm, model=model, mu=mu, sd=sd, dev=dev):
                with torch.no_grad():
                    return model(torch.tensor((Xm-mu)/sd).to(dev)).float().cpu().numpy()
            fb = FeatureBuilder(D['Y'], D['price_day'], D['cal'], D['codes'])
            preds[name] = recursive_forecast(fb, predict_fn, H)
        elif spec['type'] == 'baseline':
            preds[name] = predict_baseline(D, tuple(spec.get('weights', (0.55,0.35,0.10))))
    P = np.zeros_like(list(preds.values())[0])
    for name, p in preds.items():
        P += ens['w'][name] * p
    return np.maximum(P, 0.0)
