"""Stage 2, part 2 of 2: score the held-out test stores ONCE.

Run this only after 03_second_stage.py has finished tuning. It reads the hyperparameters
frozen in results/selected_models.json, fits each tuned model on all training stores, and
evaluates it on the test stores a single time. Nothing here feeds back into tuning or model
selection. To enforce the one-time rule it writes results/test_evaluation.lock and refuses
to run again while that file exists.

Usage:  python 04_evaluate_test.py <project root>
Outputs: results/pair_model_comparison.csv, results/store_model_comparison.csv,
         results/pair_test_predictions.csv, results/store_test_predictions.csv,
         results/store_index.csv, results/analysis_pairs.csv, info.json (test entries)
"""
import datetime
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location('stage2', HERE / '03_second_stage.py')
s2 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(s2)
OUT = s2.OUT
LOCK = OUT / 'test_evaluation.lock'


def main():
    if LOCK.exists():
        sys.exit(f'Refusing to run: the test set was already scored ({LOCK}). '
                 'The test stores are evaluated only once.')
    sel_path = OUT / 'selected_models.json'
    selected = json.load(open(sel_path))

    S = s2.setup()
    df, fcols, info = S['df'], S['fcols'], json.load(open(OUT / 'info.json'))
    X, y, se, cat, store = S['X'], S['y'], S['se'], S['cat'], S['store']
    tr, te, tau2_tr = S['tr'], S['te'], S['tau2_tr']
    w_tr, w_te = s2.re_weights(se[tr], cat[tr], tau2_tr), s2.re_weights(se[te], cat[te], tau2_tr)

    # ======================= A. pair level ====================================
    cands = s2.pair_candidates(len(fcols))
    summary = pd.read_csv(OUT / 'pair_cv_summary.csv')
    preds, test_rmse = {}, []
    for name in summary['model']:
        model = s2.build_model(cands, name, selected['pair'][name])
        fit = model.fit(X[tr], cat[tr], y[tr], w_tr)
        preds[name] = fit.predict(X[te], cat[te])
        test_rmse.append(s2.wrmse(y[te], preds[name], w_te))
    summary['test_rmse'] = test_rmse
    base = summary.loc[summary['model'] == 'Category means only', 'test_rmse'].item()
    summary['test_r2_vs_category'] = 1 - (summary['test_rmse'] / base) ** 2
    summary.to_csv(OUT / 'pair_model_comparison.csv', index=False)
    pd.DataFrame({'store': store[te], 'category': cat[te], 'elasticity': y[te], 'se': se[te],
                  'weight': w_te, **preds}).to_csv(OUT / 'pair_test_predictions.csv', index=False)
    # noise floor: weighted mean first-stage sampling variance in the test set
    info['pair_test_noise_rmse'] = float(np.sqrt(np.sum(w_te * se[te] ** 2) / np.sum(w_te)))
    info['pair_test_total_rmse_about_category_means'] = float(base)

    # ======================= B. store level ===================================
    mu_tr, _ = s2.category_stats(df.iloc[tr])
    sd = s2.store_index(df, mu_tr, tau2_tr).merge(S['sfeat'], on='store')
    sd['split'] = np.where(sd['store'].isin(S['test_stores']), 'test', 'train')
    sd.to_csv(OUT / 'store_index.csv', index=False)
    s_tr, s_te = sd[sd['split'] == 'train'], sd[sd['split'] == 'test']
    Xs_tr, ys_tr = s_tr[fcols].to_numpy(float), s_tr['index'].to_numpy(float)
    Xs_te, ys_te = s_te[fcols].to_numpy(float), s_te['index'].to_numpy(float)

    s_cands = s2.store_candidates(len(fcols))
    s_summary = pd.read_csv(OUT / 'store_cv_summary.csv')
    s_preds, s_rmse = {'store': s_te['store'].to_numpy(), 'index': ys_te}, []
    for name in s_summary['model']:
        model = s2.build_model(s_cands, name, selected['store'][name])
        s_preds[name] = s2.fit_predict_store(model, Xs_tr, ys_tr, Xs_te)
        s_rmse.append(float(np.sqrt(np.mean((ys_te - s_preds[name]) ** 2))))
    s_summary['test_rmse'] = s_rmse
    sbase = s_summary.loc[s_summary['model'] == 'Mean only', 'test_rmse'].item()
    s_summary['test_r2_vs_mean'] = 1 - (s_summary['test_rmse'] / sbase) ** 2
    s_summary.to_csv(OUT / 'store_model_comparison.csv', index=False)
    pd.DataFrame(s_preds).to_csv(OUT / 'store_test_predictions.csv', index=False)

    df.to_csv(OUT / 'analysis_pairs.csv', index=False)
    json.dump(info, open(OUT / 'info.json', 'w'), indent=2)
    LOCK.write_text(json.dumps({
        'scored_at': datetime.datetime.now().isoformat(timespec='seconds'),
        'selected_models_sha256': hashlib.sha256(sel_path.read_bytes()).hexdigest()}, indent=2))
    print(summary[['model', 'cv_rmse', 'test_rmse']].round(4).to_string(index=False))
    print(s_summary[['model', 'cv_rmse', 'test_rmse']].round(4).to_string(index=False))
    print(f'Test set scored once; lock written to {LOCK}.')


if __name__ == '__main__':
    main()
