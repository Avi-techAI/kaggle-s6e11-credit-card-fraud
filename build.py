import json
cells = []
def md(s): cells.append({"cell_type":"markdown","metadata":{},"source":s})
def code(s): cells.append({"cell_type":"code","metadata":{},"execution_count":None,"outputs":[],"source":s})

md("""# Predicting Credit Card Fraud: Playground Series S6E11
**Author:** Avdhesh Thakur

Goal: predict the probability that a transaction is fraudulent (`is_fraud`).
Metric: ROC AUC (Area Under the Receiver Operating Characteristic Curve).

Approach: light feature preparation, then LightGBM (Light Gradient Boosting Machine) and XGBoost (Extreme Gradient Boosting) trained with 5 fold stratified cross validation, blended by rank average.""")

code("""import os, glob, warnings
import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from scipy.stats import rankdata
warnings.filterwarnings('ignore')

def find(name):
    hits = glob.glob(f'/kaggle/input/**/{name}', recursive=True)
    return hits[0]

train = pd.read_csv(find('train.csv'))
test = pd.read_csv(find('test.csv'))
sub = pd.read_csv(find('sample_submission.csv'))
TARGET, ID = 'is_fraud', 'id'
print(train.shape, test.shape)
print('Fraud rate:', train[TARGET].mean().round(4))
train.head()""")

code("""# Quick EDA (Exploratory Data Analysis): column types, missing values, cardinality
info = pd.DataFrame({'dtype': train.dtypes.astype(str),
                     'missing': train.isna().sum(),
                     'nunique': train.nunique()})
info""")

code("""# Feature preparation
features = [c for c in train.columns if c not in (TARGET, ID)]
full = pd.concat([train[features], test[features]], axis=0, ignore_index=True)
n_train = len(train)

# Boolean flags: convert to 0/1 integers
bool_cols = full.select_dtypes(include='bool').columns.tolist()
full[bool_cols] = full[bool_cols].astype(int)

obj_cols = full.select_dtypes(include=['object', 'string']).columns.tolist()
for c in obj_cols:
    s = full[c]
    # Date or time strings: expand into numeric parts
    parsed = pd.to_datetime(s, errors='coerce') if s.dtype == object else None
    if parsed is not None and parsed.notna().mean() > 0.9:
        full[c + '_hour'] = parsed.dt.hour
        full[c + '_dow'] = parsed.dt.dayofweek
        full[c + '_day'] = parsed.dt.day
        full[c + '_month'] = parsed.dt.month
        full[c + '_ts'] = parsed.astype('int64') // 10**9
        full.drop(columns=c, inplace=True)
    elif s.nunique() > 0.5 * len(s):
        # Near unique text (e.g. identifiers): frequency only
        full[c + '_freq'] = s.map(s.value_counts())
        full.drop(columns=c, inplace=True)
    else:
        full[c + '_freq'] = s.map(s.value_counts())
        full[c] = s.astype(str).astype('category')

cat_cols = full.select_dtypes(include='category').columns.tolist()
X = full.iloc[:n_train].reset_index(drop=True)
X_test = full.iloc[n_train:].reset_index(drop=True)
y = train[TARGET].values
print('Features:', X.shape[1], '| categorical:', cat_cols)""")

code("""skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

lgb_params = dict(objective='binary', metric='auc', learning_rate=0.03, num_leaves=63,
                  min_child_samples=50, feature_fraction=0.7, bagging_fraction=0.8,
                  bagging_freq=1, lambda_l2=1.0, n_estimators=5000, verbose=-1, random_state=42)

oof_lgb = np.zeros(len(X)); pred_lgb = np.zeros(len(X_test))
for fold, (tr, va) in enumerate(skf.split(X, y)):
    m = lgb.LGBMClassifier(**lgb_params)
    m.fit(X.iloc[tr], y[tr], eval_set=[(X.iloc[va], y[va])],
          callbacks=[lgb.early_stopping(200, verbose=False)])
    oof_lgb[va] = m.predict_proba(X.iloc[va])[:, 1]
    pred_lgb += m.predict_proba(X_test)[:, 1] / skf.n_splits
    print(f'LGBM fold {fold}: AUC {roc_auc_score(y[va], oof_lgb[va]):.5f}')
print('LGBM CV AUC:', round(roc_auc_score(y, oof_lgb), 5))""")

code("""xgb_params = dict(n_estimators=5000, learning_rate=0.03, max_depth=7, subsample=0.8,
                  colsample_bytree=0.7, min_child_weight=5, reg_lambda=1.0,
                  tree_method='hist', enable_categorical=True, eval_metric='auc',
                  early_stopping_rounds=200, random_state=42)

oof_xgb = np.zeros(len(X)); pred_xgb = np.zeros(len(X_test))
for fold, (tr, va) in enumerate(skf.split(X, y)):
    m = xgb.XGBClassifier(**xgb_params)
    m.fit(X.iloc[tr], y[tr], eval_set=[(X.iloc[va], y[va])], verbose=False)
    oof_xgb[va] = m.predict_proba(X.iloc[va])[:, 1]
    pred_xgb += m.predict_proba(X_test)[:, 1] / skf.n_splits
    print(f'XGB fold {fold}: AUC {roc_auc_score(y[va], oof_xgb[va]):.5f}')
print('XGB CV AUC:', round(roc_auc_score(y, oof_xgb), 5))""")

code("""# Rank average blend (AUC only cares about ordering)
def r(a): return rankdata(a) / len(a)
oof_blend = 0.5 * r(oof_lgb) + 0.5 * r(oof_xgb)
print('Blend CV AUC:', round(roc_auc_score(y, oof_blend), 5))

sub[TARGET] = 0.5 * r(pred_lgb) + 0.5 * r(pred_xgb)
sub[ID] = test[ID].values
sub.to_csv('submission.csv', index=False)
sub.head()""")

nb = {"cells":cells,"metadata":{"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"},
      "language_info":{"name":"python"}},"nbformat":4,"nbformat_minor":4}
json.dump(nb, open('s6e11-credit-card-fraud.ipynb','w'), indent=1)
