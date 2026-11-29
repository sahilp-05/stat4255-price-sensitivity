"""Stage 1: estimate a price elasticity for every store x category pair.

For each category file (Dominick's Finer Foods movement data) and each store we fit

    log(move) = alpha_upc + gamma_quarter + beta * log(price / qty) + delta * promo + error

by OLS with UPC fixed effects (within transformation) and quarter-of-sample
fixed effects. beta is the elasticity. Standard errors are clustered by week.

Usage:  python 01_first_stage.py <raw movement dir> <output dir> <category code>
Writes <output dir>/fs_<code>.csv and <output dir>/log_<code>.csv
"""
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

CATEGORIES = {
    'ana': 'Analgesics', 'bat': 'Bath Soap', 'ber': 'Beer',
    'bjc': 'Bottled Juices', 'cer': 'Cereals', 'che': 'Cheeses',
    'cig': 'Cigarettes', 'coo': 'Cookies', 'cra': 'Crackers',
    'cso': 'Canned Soup', 'did': 'Dish Detergent', 'fec': 'Front-End Candies',
    'frd': 'Frozen Dinners', 'fre': 'Frozen Entrees', 'frj': 'Frozen Juices',
    'fsf': 'Fabric Softeners', 'gro': 'Grooming Products',
    'lnd': 'Laundry Detergents', 'oat': 'Oatmeal', 'ptw': 'Paper Towels',
    'sdr': 'Soft Drinks', 'sha': 'Shampoos', 'sna': 'Snack Crackers',
    'soa': 'Soaps', 'tbr': 'Toothbrushes', 'tna': 'Canned Tuna',
    'tpa': 'Toothpastes', 'tti': 'Bathroom Tissues',
}

MIN_WEEKS_PER_UPC = 26     # a UPC must sell in at least 26 weeks in a store
PRICE_OUTLIER = np.log(3)  # drop prices more than 3x away from the UPC's median
WEEKS_PER_QUARTER = 13

DTYPES = {'STORE': 'float64', 'UPC': 'float64', 'WEEK': 'float64', 'MOVE': 'float64',
          'QTY': 'float64', 'PRICE': 'float64', 'SALE': 'string', 'OK': 'float64'}


def read_category(zip_path):
    """Read one movement file in chunks and keep valid rows with positive sales."""
    zf = zipfile.ZipFile(zip_path)
    member = [m for m in zf.namelist() if m.lower().endswith('.csv')][0]
    raw_rows, keep = 0, []
    with zf.open(member) as fh:
        for chunk in pd.read_csv(fh, usecols=list(DTYPES), dtype=DTYPES,
                                 chunksize=3_000_000):
            raw_rows += len(chunk)
            ok = (chunk[['STORE', 'UPC', 'WEEK']].notna().all(axis=1) &
                  (chunk['OK'] == 1) & (chunk['MOVE'] > 0) &
                  (chunk['PRICE'] > 0) & (chunk['QTY'] > 0))
            c = chunk.loc[ok]
            keep.append(pd.DataFrame({
                'store': c['STORE'].to_numpy().astype('int64'),
                'upc': c['UPC'].to_numpy().astype('int64'),
                'week': c['WEEK'].to_numpy().astype('int64'),
                'lmove': np.log(c['MOVE'].to_numpy()),
                'lprice': np.log(c['PRICE'].to_numpy() / c['QTY'].to_numpy()),
                # B = bonus buy, C = coupon, S = simple price reduction (any code = promotion)
                'promo': c['SALE'].fillna('').str.strip().ne('').to_numpy().astype('float64'),
            }))
    return pd.concat(keep, ignore_index=True), raw_rows


def clean(df):
    """Drop price outliers and thinly sold UPCs within each store."""
    med = df.groupby(['store', 'upc'])['lprice'].transform('median')
    df = df.loc[(df['lprice'] - med).abs() <= PRICE_OUTLIER]
    n_weeks = df.groupby(['store', 'upc'])['week'].transform('size')
    return df.loc[n_weeks >= MIN_WEEKS_PER_UPC].copy()


def fit_store(d):
    """Within-UPC OLS with quarter dummies and week-clustered SEs for one store."""
    d = d.sort_values('upc')
    quarter = (d['week'].to_numpy() // WEEKS_PER_QUARTER)
    q_dummies = pd.get_dummies(quarter, prefix='q', drop_first=True, dtype='float64')
    X = pd.concat([d[['lprice', 'promo']].reset_index(drop=True), q_dummies], axis=1)
    X = X.loc[:, X.std() > 0]  # drop constant columns (e.g. promo never flagged)
    y = d['lmove'].to_numpy()
    g = d['upc'].to_numpy()

    # within transformation (removes alpha_upc)
    Xd = X - X.groupby(g).transform('mean').to_numpy()
    yd = y - pd.Series(y).groupby(g).transform('mean').to_numpy()
    Xd = Xd.loc[:, Xd.abs().sum() > 1e-12]
    Xm = Xd.to_numpy()

    XtX_inv = np.linalg.pinv(Xm.T @ Xm)
    b = XtX_inv @ Xm.T @ yd
    e = yd - Xm @ b

    n, k = Xm.shape
    n_upc = len(np.unique(g))
    dof = n - k - n_upc
    # cluster-robust (CR1) covariance, clusters = weeks
    scores = pd.DataFrame(Xm * e[:, None]).groupby(d['week'].to_numpy()).sum().to_numpy()
    G = scores.shape[0]
    meat = scores.T @ scores
    V = XtX_inv @ meat @ XtX_inv * (G / (G - 1)) * ((n - 1) / dof)
    sigma2 = e @ e / dof

    cols = list(Xd.columns)
    i_p = cols.index('lprice')
    out = {
        'elasticity': b[i_p],
        'se': np.sqrt(V[i_p, i_p]),
        'se_iid': np.sqrt(sigma2 * XtX_inv[i_p, i_p]),
        'n_obs': n, 'n_upc': n_upc, 'n_weeks': G,
        'sd_price_within': Xd['lprice'].std(),
        'promo_share': d['promo'].mean(),
        'r2_within': 1 - (e @ e) / (yd @ yd),
    }
    if 'promo' in cols:
        out['promo_coef'] = b[cols.index('promo')]
        out['promo_se'] = np.sqrt(V[cols.index('promo'), cols.index('promo')])
    else:
        out['promo_coef'] = np.nan
        out['promo_se'] = np.nan
    return out


def main():
    raw_dir, out_dir, code = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
    zips = sorted(raw_dir.glob(f'w{code}*.zip'))
    df, raw_rows = read_category(zips[0])
    valid_rows = len(df)
    df = clean(df)
    log = {'category': code, 'raw_rows': raw_rows, 'valid_rows': valid_rows,
           'clean_rows': len(df), 'n_upc': df['upc'].nunique(),
           'n_store': df['store'].nunique(), 'promo_share': df['promo'].mean()}
    rows = []
    for store, d in df.groupby('store'):
        if len(d) < 100:  # too little data to estimate anything
            continue
        res = fit_store(d)
        res.update({'store': int(store), 'category': code,
                    'category_name': CATEGORIES[code]})
        rows.append(res)
    pd.DataFrame(rows).to_csv(out_dir / f'fs_{code}.csv', index=False)
    pd.DataFrame([log]).to_csv(out_dir / f'log_{code}.csv', index=False)
    print(log, flush=True)


if __name__ == '__main__':
    main()
