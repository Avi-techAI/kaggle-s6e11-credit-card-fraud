# Predicting Credit Card Fraud: Kaggle Playground Series S6E11

Author: **Avdhesh Thakur**

Solution notebook for the Kaggle competition [Predicting Credit Card Fraud](https://www.kaggle.com/competitions/playground-series-s6e11).

* **Target:** `is_fraud` (probability)
* **Metric:** ROC AUC (Area Under the Receiver Operating Characteristic Curve)
* **Model:** LightGBM and XGBoost, 5 fold stratified cross validation, rank average blend

## Results

| Model | 5 fold CV AUC |
|---|---|
| LightGBM | 0.94606 |
| XGBoost | 0.94618 |
| Rank blend | 0.94648 |

**Public leaderboard score:** 0.94665

## Files

* `s6e11-credit-card-fraud.ipynb`: full notebook (EDA, feature preparation, training, submission)
* `build.py`: script that generates the notebook

## How to run

Open the notebook on Kaggle with the competition data attached and choose *Run All*. It writes `submission.csv`.
