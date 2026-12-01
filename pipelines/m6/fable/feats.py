import numpy as np, pandas as pd
H = 20
def load(inp):
    px = pd.read_csv(inp + '/prices.csv', index_col=0, parse_dates=True).sort_index()
    return px
def features_at(px, t):
    """features using prices up to and including row index t (inclusive). returns DataFrame assets x feats"""
    P = px.iloc[:t+1]
    lr = np.log(P).diff()
    last = P.iloc[-1]
    f = {}
    for k in [1,5,10,21,42,63,126,252]:
        f[f'r{k}'] = np.log(last / P.iloc[-1-k]) if len(P) > k else np.nan
    for k in [10,21,63,126]:
        f[f'v{k}'] = lr.iloc[-k:].std()
    f['v21_63'] = f['v21'] / f['v63']
    mkt = lr.mean(axis=1)
    f['beta63'] = lr.iloc[-63:].apply(lambda c: c.cov(mkt.iloc[-63:])) / mkt.iloc[-63:].var()
    f['corr63'] = lr.iloc[-63:].corrwith(mkt.iloc[-63:])
    f['dd252'] = last / P.iloc[-252:].max() - 1
    f['hi252'] = last / P.iloc[-252:].min() - 1
    f['skew63'] = lr.iloc[-63:].skew()
    f['nobs'] = P.notna().sum()
    F = pd.DataFrame(f)
    F = F[last.notna()]
    # cross-sectional ranks
    for c in list(F.columns):
        if c != 'nobs':
            F['rk_' + c] = F[c].rank(pct=True)
    F['mkt_r21'] = mkt.iloc[-21:].sum(); F['mkt_v21'] = mkt.iloc[-21:].std()
    return F
def quintile_labels(fwd):
    r = fwd.rank(method='average')
    n = r.notna().sum()
    q = np.ceil(r / n * 5).clip(1, 5) - 1
    return q
