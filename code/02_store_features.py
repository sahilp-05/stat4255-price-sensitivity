"""Build one row of predictors per store from the demographics and customer count files.

Usage:  python 02_store_features.py <demo.dta> <ccount.dta> <output csv>
"""
import sys

import numpy as np
import pandas as pd

# Census demographics of each store's trading area plus a few store/competition
# variables. The demo file also has elasticities estimated in earlier research
# (selas*, uelas*, lift*, ...) which we deliberately leave out.
DEMOGRAPHICS = [
    'age9', 'age60', 'ethnic', 'educ', 'nocar', 'income', 'incsigma', 'hsizeavg',
    'hsize1', 'hsize2', 'hsize34', 'hsize567', 'hh3plus', 'hh4plus', 'workwom',
    'sinhouse', 'density', 'hval150', 'hval200', 'hvalmean', 'single', 'retired',
    'unemp', 'wrkch5', 'wrkch17', 'nwrkch5', 'nwrkch17', 'wrkch', 'nwrkch',
    'wrkwch', 'wrkwnch', 'telephn', 'mortgage', 'nwhite', 'poverty',
    'shpcons', 'shphurr', 'shpavid', 'shpkstr', 'shpunft', 'shpbird', 'shopindx',
]
STORE_VARS = ['urban', 'cubdist', 'omnidist']


def main():
    demo_path, ccount_path, out_path = sys.argv[1:4]
    demo = pd.read_stata(demo_path)
    demo = demo.dropna(subset=['store'])
    demo['store'] = demo['store'].astype(int)
    demo = demo.drop_duplicates('store')
    X = demo[['store'] + DEMOGRAPHICS + STORE_VARS].copy()

    cc = pd.read_stata(ccount_path, columns=['store', 'custcoun'])
    cc = cc.loc[cc['custcoun'] > 0]
    traffic = cc.groupby('store')['custcoun'].mean().rename('log_customers')
    traffic = np.log(traffic).reset_index()
    traffic['store'] = traffic['store'].astype(int)

    X = X.merge(traffic, on='store', how='left')
    X.to_csv(out_path, index=False)
    print(X.shape)
    print(X.isna().sum()[X.isna().sum() > 0])


if __name__ == '__main__':
    main()
