"""Stage 2, part 1 of 2: tune the models with cross-validation (no test data).

Inputs : data/processed/elasticities.csv     (one row per store x category, from 01)
         data/processed/store_features.csv   (one row per store, from 02)
Outputs: results/pair_tuning.csv, results/store_tuning.csv, results/selected_models.json,
         results/pair_cv_summary.csv, results/store_cv_summary.csv, coefficient files, info.json

Two analyses, each tuned by cross-validation on the TRAINING stores only:
  A. pair level  (store x category):  elasticity ~ category + store features
  B. store level (store):             store sensitivity index ~ store features
This script never scores the held-out test stores. That happens once, after tuning is
frozen, in 04_evaluate_test.py.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SEED = 4255
ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]
DATA, OUT = ROOT / 'data' / 'processed', ROOT / 'results'
OUT.mkdir(exist_ok=True)

# Filters for the first-stage estimates (instructor comment: drop store-category
# pairs with little price variation).
MIN_SD_PRICE = 0.03   # within-UPC SD of log unit price
MIN_OBS = 500         # UPC-weeks behind the estimate
# exact linear combinations of other columns, dropped so OLS is identified
REDUNDANT = ['hsize1', 'hh3plus', 'wrkch', 'nwrkch']


# ----------------------------------------------------------------------------
# data
# ----------------------------------------------------------------------------
def load_data():
    el = pd.read_csv(DATA / 'elasticities.csv')
    feats = pd.read_csv(DATA / 'store_features.csv').drop(columns=REDUNDANT)
    n_all = len(el)
    keep = (el['sd_price_within'] >= MIN_SD_PRICE) & (el['n_obs'] >= MIN_OBS)
    el = el.loc[keep]
    n_filtered = len(el)
    df = el.merge(feats.dropna(), on='store', how='inner')
    feature_cols = [c for c in feats.columns if c != 'store']
    info = {'pairs_first_stage': n_all, 'pairs_after_filter': n_filtered,
            'pairs_with_features': len(df), 'stores': df['store'].nunique(),
            'categories': df['category'].nunique(), 'n_features': len(feature_cols)}
    return df.reset_index(drop=True), feature_cols, info


def tau2_by_category(y, se, cat):
    """DerSimonian-Laird between-store variance of the true elasticity, per category."""
    out = {}
    for c in np.unique(cat):
        m = cat == c
        w = 1 / se[m] ** 2
        mu = np.sum(w * y[m]) / np.sum(w)
        Q = np.sum(w * (y[m] - mu) ** 2)
        denom = np.sum(w) - np.sum(w ** 2) / np.sum(w)
        out[c] = max(0.0, (Q - (m.sum() - 1)) / denom)
    return out


def re_weights(se, cat, tau2):
    """Random-effects inverse-variance weights 1 / (se^2 + tau_c^2)."""
    return 1 / (se ** 2 + np.array([tau2[c] for c in cat]))


def wrmse(y, yhat, w):
    return float(np.sqrt(np.sum(w * (y - yhat) ** 2) / np.sum(w)))


# ----------------------------------------------------------------------------
# models: each predicts the deviation from the (training) category mean
# ----------------------------------------------------------------------------
class CategoryCentered:
    """Fit the weighted category means on the training data, then fit `model`
    to the deviations from those means using the store features
    (plus category dummies and/or category x feature interactions if asked)."""

    def __init__(self, model=None, use_cat_dummies=False, interactions=False):
        self.model, self.use_cat_dummies, self.interactions = model, use_cat_dummies, interactions

    def _design(self, X, cat):
        parts = [X]
        if self.use_cat_dummies or self.interactions:
            D = (cat[:, None] == self.cats_[None, :]).astype(float)
        if self.use_cat_dummies:
            parts.append(D)
        if self.interactions:
            Z = (X - self.x_mean_) / self.x_sd_
            parts.append((Z[:, :, None] * D[:, None, :]).reshape(len(X), -1))
        return np.hstack(parts)

    def fit(self, X, cat, y, w):
        self.cats_ = np.unique(cat)
        self.mu_ = {c: np.sum(w[cat == c] * y[cat == c]) / np.sum(w[cat == c]) for c in self.cats_}
        self.x_mean_, self.x_sd_ = X.mean(0), X.std(0) + 1e-12
        if self.model is not None:
            r = y - np.array([self.mu_[c] for c in cat])
            self.fitted_ = clone(self.model)
            last = self.fitted_.steps[-1][0] if isinstance(self.fitted_, Pipeline) else None
            kw = {f'{last}__sample_weight': w} if last else {'sample_weight': w}
            self.fitted_.fit(self._design(X, cat), r, **kw)
        return self

    def predict(self, X, cat):
        base = np.array([self.mu_[c] for c in cat])
        if self.model is None:
            return base
        return base + self.fitted_.predict(self._design(X, cat))


def scaled(est):
    return Pipeline([('scale', StandardScaler()), ('est', est)])


def pcr(m):
    return Pipeline([('scale', StandardScaler()), ('pca', PCA(n_components=m)),
                     ('est', LinearRegression())])


ALPHAS_RIDGE = np.logspace(-2, 5, 29)
ALPHAS_LASSO = np.logspace(-5, -0.5, 28)


def pair_candidates(p):
    """Model families and their hyperparameter grids for the pair-level problem."""
    return {
        'Category means only': [({}, CategoryCentered())],
        'Linear regression (OLS)': [({}, CategoryCentered(scaled(LinearRegression())))],
        'Ridge': [({'alpha': a}, CategoryCentered(scaled(Ridge(alpha=a)))) for a in ALPHAS_RIDGE],
        'Lasso': [({'alpha': a}, CategoryCentered(scaled(Lasso(alpha=a, max_iter=200000))))
                  for a in ALPHAS_LASSO],
        'Lasso + category interactions': [
            ({'alpha': a}, CategoryCentered(scaled(Lasso(alpha=a, max_iter=200000)), interactions=True))
            for a in np.logspace(-4, -0.5, 15)],
        'PCR': [({'M': m}, CategoryCentered(pcr(m))) for m in range(1, p + 1)],
        'Random forest': [
            ({'max_features': mf, 'min_samples_leaf': leaf},
             CategoryCentered(RandomForestRegressor(n_estimators=500, max_features=mf,
                                                    min_samples_leaf=leaf, random_state=SEED,
                                                    n_jobs=-1), use_cat_dummies=True))
            for mf in [0.05, 0.1, 0.33, 0.6] for leaf in [1, 2, 5, 20, 50]],
        'Boosting': [
            ({'n_estimators': B, 'max_depth': d, 'learning_rate': lr},
             CategoryCentered(GradientBoostingRegressor(n_estimators=B, max_depth=d,
                                                        learning_rate=lr, subsample=0.8,
                                                        random_state=SEED), use_cat_dummies=True))
            for B in [300, 600, 1000] for d in [2, 3, 4] for lr in [0.01, 0.03, 0.1]],
    }


def cv_pair(model, X, cat, y, se, folds):
    """Grouped CV. tau^2 (hence the weights) is re-estimated in each training fold."""
    scores = []
    for tr, va in folds:
        t2 = tau2_by_category(y[tr], se[tr], cat[tr])
        m = model.fit(X[tr], cat[tr], y[tr], re_weights(se[tr], cat[tr], t2))
        scores.append(wrmse(y[va], m.predict(X[va], cat[va]), re_weights(se[va], cat[va], t2)))
    return float(np.mean(scores)), float(np.std(scores, ddof=1) / np.sqrt(len(scores)))


# ----------------------------------------------------------------------------
# store-level index
# ----------------------------------------------------------------------------
def store_index(df, mu, tau2):
    """Precision-weighted average of a store's deviations from the category means."""
    d = df.assign(dev=df['elasticity'] - df['category'].map(mu),
                  w=re_weights(df['se'].to_numpy(), df['category'].to_numpy(), tau2))
    g = d.groupby('store')
    idx = g.apply(lambda s: np.sum(s['w'] * s['dev']) / np.sum(s['w']), include_groups=False)
    # sampling SE of the index (from the first-stage SEs only)
    se = g.apply(lambda s: np.sqrt(np.sum(s['w'] ** 2 * s['se'] ** 2)) / np.sum(s['w']),
                 include_groups=False)
    ncat = g.size()
    return pd.DataFrame({'index': idx, 'index_se': se, 'n_categories': ncat}).reset_index()


def category_stats(d):
    """Weighted category means and tau^2 estimated from the pairs in d."""
    y, se, cat = d['elasticity'].to_numpy(), d['se'].to_numpy(), d['category'].to_numpy()
    t2 = tau2_by_category(y, se, cat)
    w = re_weights(se, cat, t2)
    mu = {c: np.sum(w[cat == c] * y[cat == c]) / np.sum(w[cat == c]) for c in np.unique(cat)}
    return mu, t2


def store_cv_folds(pairs_tr, feats, fcols, folds, store_ids):
    """For each fold, rebuild the store index using ONLY the fold's training stores
    (category means and tau^2), so the response never uses validation-store data."""
    out = []
    for tr, va in folds:
        mu, t2 = category_stats(pairs_tr[pairs_tr['store'].isin(store_ids[tr])])
        idx = store_index(pairs_tr, mu, t2).set_index('store')['index']
        f = feats.set_index('store')
        out.append((f.loc[store_ids[tr], fcols].to_numpy(float), idx.loc[store_ids[tr]].to_numpy(float),
                    f.loc[store_ids[va], fcols].to_numpy(float), idx.loc[store_ids[va]].to_numpy(float)))
    return out


def store_candidates(p):
    return {
        'Mean only': [({}, None)],
        'Linear regression (OLS)': [({}, scaled(LinearRegression()))],
        'Ridge': [({'alpha': a}, scaled(Ridge(alpha=a))) for a in ALPHAS_RIDGE],
        'Lasso': [({'alpha': a}, scaled(Lasso(alpha=a, max_iter=200000)))
                  for a in np.logspace(-4, -0.5, 28)],
        'PCR': [({'M': m}, pcr(m)) for m in range(1, p + 1)],
        'Random forest': [
            ({'max_features': mf, 'min_samples_leaf': leaf},
             RandomForestRegressor(n_estimators=500, max_features=mf, min_samples_leaf=leaf,
                                   random_state=SEED, n_jobs=-1))
            for mf in [0.1, 0.33, 0.6] for leaf in [1, 2, 5, 10]],
        'Boosting': [
            ({'n_estimators': B, 'max_depth': d, 'learning_rate': lr},
             GradientBoostingRegressor(n_estimators=B, max_depth=d, learning_rate=lr,
                                       subsample=0.8, random_state=SEED))
            for B in [50, 100, 300] for d in [1, 2, 3] for lr in [0.01, 0.03]],
    }


def fit_predict_store(model, Xtr, ytr, Xte):
    if model is None:
        return np.full(len(Xte), ytr.mean())
    return clone(model).fit(Xtr, ytr).predict(Xte)


def cv_store(model, fold_data):
    s = [np.sqrt(np.mean((yva - fit_predict_store(model, Xtr, ytr, Xva)) ** 2))
         for Xtr, ytr, Xva, yva in fold_data]
    return float(np.mean(s)), float(np.std(s, ddof=1) / np.sqrt(len(s)))


# ----------------------------------------------------------------------------
def setup():
    """Load the data and make the single train/test split of STORES (shared with 04)."""
    df, fcols, info = load_data()
    X = df[fcols].to_numpy(float)
    y = df['elasticity'].to_numpy(float)
    se = df['se'].to_numpy(float)
    cat = df['category'].to_numpy()
    store = df['store'].to_numpy()
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    tr, te = next(gss.split(X, y, groups=store))
    test_stores = sorted(np.unique(store[te]).tolist())
    info.update({'train_stores': int(len(np.unique(store[tr]))), 'test_stores': len(test_stores),
                 'train_pairs': int(len(tr)), 'test_pairs': int(len(te))})
    df['split'] = np.where(np.isin(store, test_stores), 'test', 'train')
    # tau^2 (and so all weights) come from the training stores only
    tau2_tr = tau2_by_category(y[tr], se[tr], cat[tr])
    df['weight'] = re_weights(se, cat, tau2_tr)
    sfeat = df.groupby('store')[fcols].first().reset_index()
    return dict(df=df, fcols=fcols, info=info, X=X, y=y, se=se, cat=cat, store=store,
                tr=tr, te=te, test_stores=test_stores, tau2_tr=tau2_tr, sfeat=sfeat)


def build_model(candidates, name, params_json):
    """Rebuild the model whose hyperparameters were selected by CV."""
    for params, model in candidates[name]:
        if json.dumps(params) == params_json:
            return model
    raise ValueError(f'no candidate for {name} with {params_json}')


def main():
    S = setup()
    df, fcols, info = S['df'], S['fcols'], S['info']
    X, y, se, cat, store, tr = S['X'], S['y'], S['se'], S['cat'], S['store'], S['tr']
    w_tr = re_weights(se[tr], cat[tr], S['tau2_tr'])
    selected = {'pair': {}, 'store': {}}

    # ======================= A. pair-level tuning =============================
    gkf = GroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    folds = list(gkf.split(X[tr], y[tr], groups=store[tr]))
    tuning, summary = [], []
    for name, grid in pair_candidates(len(fcols)).items():
        res = []
        for params, model in grid:
            m, s = cv_pair(model, X[tr], cat[tr], y[tr], se[tr], folds)
            res.append((m, s, params, model))
            tuning.append({'model': name, 'params': json.dumps(params), 'cv_rmse': m, 'cv_se': s})
        m, s, params, model = min(res, key=lambda r: r[0])
        selected['pair'][name] = json.dumps(params)
        summary.append({'model': name, 'best_params': json.dumps(params), 'cv_rmse': m, 'cv_se': s})
        print(f'[pair] {name:32s} cv={m:.4f} ({s:.4f}) {params}', flush=True)
        # training-store fits used only for interpretation (no test data)
        if name in ('Lasso', 'Lasso + category interactions', 'Random forest'):
            fit = model.fit(X[tr], cat[tr], y[tr], w_tr)
            if name == 'Lasso':
                pd.Series(fit.fitted_.named_steps['est'].coef_, index=fcols).to_csv(
                    OUT / 'pair_lasso_coefs.csv', header=['coef'])
            elif name == 'Lasso + category interactions':
                info['lasso_int_nonzero'] = int(np.sum(fit.fitted_.named_steps['est'].coef_ != 0))
            else:
                names = fcols + [f'cat_{c}' for c in fit.cats_]
                pd.Series(fit.fitted_.feature_importances_, index=names).sort_values(
                    ascending=False).to_csv(OUT / 'pair_rf_importance.csv', header=['importance'])
    pd.DataFrame(summary).to_csv(OUT / 'pair_cv_summary.csv', index=False)
    pd.DataFrame(tuning).to_csv(OUT / 'pair_tuning.csv', index=False)

    # ======================= B. store-level tuning ============================
    d_tr = df.iloc[tr]
    mu_tr, _ = category_stats(d_tr)
    s_tr = store_index(d_tr, mu_tr, S['tau2_tr']).merge(S['sfeat'], on='store')
    Xs_tr, ys_tr = s_tr[fcols].to_numpy(float), s_tr['index'].to_numpy(float)

    # how much of the spread in the index is real (not first-stage noise)?
    info['store_index_sd_train'] = float(ys_tr.std(ddof=1))
    info['store_index_mean_se_train'] = float(np.sqrt(np.mean(s_tr['index_se'] ** 2)))
    info['store_index_reliability'] = float(
        1 - np.mean(s_tr['index_se'] ** 2) / ys_tr.var(ddof=1))

    # 10-fold CV repeated 5 times on the training stores; the index is rebuilt in each fold
    sfolds = [f for r in range(5)
              for f in KFold(10, shuffle=True, random_state=SEED + r).split(Xs_tr)]
    sfold_data = store_cv_folds(d_tr, S['sfeat'], fcols, sfolds, s_tr['store'].to_numpy())
    s_summary, s_tuning, s_best = [], [], {}
    for name, grid in store_candidates(len(fcols)).items():
        res = []
        for params, model in grid:
            m, s = cv_store(model, sfold_data)
            res.append((m, s, params, model))
            s_tuning.append({'model': name, 'params': json.dumps(params), 'cv_rmse': m, 'cv_se': s})
        m, s, params, model = min(res, key=lambda r: r[0])
        s_best[name] = model
        selected['store'][name] = json.dumps(params)
        s_summary.append({'model': name, 'best_params': json.dumps(params), 'cv_rmse': m, 'cv_se': s})
        print(f'[store] {name:28s} cv={m:.4f} ({s:.4f}) {params}', flush=True)
    pd.DataFrame(s_summary).to_csv(OUT / 'store_cv_summary.csv', index=False)
    pd.DataFrame(s_tuning).to_csv(OUT / 'store_tuning.csv', index=False)

    # training-store fits used only for interpretation (no test data)
    lasso_s = clone(s_best['Lasso']).fit(Xs_tr, ys_tr)
    pd.Series(lasso_s.named_steps['est'].coef_, index=fcols).to_csv(
        OUT / 'store_lasso_coefs.csv', header=['coef'])
    rf_s = clone(s_best['Random forest']).fit(Xs_tr, ys_tr)
    pd.Series(rf_s.feature_importances_, index=fcols).sort_values(ascending=False).to_csv(
        OUT / 'store_rf_importance.csv', header=['importance'])

    json.dump(selected, open(OUT / 'selected_models.json', 'w'), indent=2)
    pd.Series(S['tau2_tr']).to_csv(OUT / 'tau2_train.csv', header=['tau2'])
    json.dump(info, open(OUT / 'info.json', 'w'), indent=2)
    print('Tuning done; selected models frozen in results/selected_models.json.')
    print('Now run 04_evaluate_test.py ONCE to score the test stores.')


if __name__ == '__main__':
    main()
