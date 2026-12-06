# Liquidity Stress Prediction for Mobile-Money Customers

**Can we spot, 30 days in advance, which mobile-money customers are about to run short of cash, so the provider can reach out before they leave the network or miss essential payments?**

This project builds and compares six machine-learning models on 40,000 labelled customer records and finds that the best, a tuned **LightGBM** model, ranks customers by risk with **ROC-AUC 0.87** and **PR-AUC 0.60** (random guessing is 0.15), catching about 7 in 10 stressed customers at its standard setting.

> Search this file for `[TO FILL` to find the items still waiting for team details.

---

## 1. The problem

Mobile-money customers sometimes run out of liquid cash within a month. When that happens they may stop using the wallet, miss payments or churn. If the provider can identify them early, it can offer a short-term top-up, a savings nudge or a call before it is too late.

**Task:** binary classification. The target `liquidity_stress_next_30d` is `1` if the customer is stressed in the next 30 days and `0` if not.

**Why accuracy alone misleads:** only 15% of customers are stressed. A model that predicts "nobody is stressed" is 85% accurate and finds no one. Models are therefore judged mainly on **PR-AUC, ROC-AUC, recall, precision and F1 for the stressed class**.

**The key trade-off:** missing a stressed customer is assumed to cost far more than sending one unnecessary message. We therefore focus on recall, while watching precision so the retention team is not flooded with false alarms.

## 2. The data

| Item | Detail |
|---|---|
| Labelled customer records (train) | 40,000 |
| Unlabelled records (test) | 30,000 (no target, kept for scoring) |
| Class balance | 15% stressed, 85% not stressed |
| Input features | 182 (177 numeric, 5 categorical): profile details, six months of paybill, merchant-pay, bank-transfer, mobile-money send, received, deposit and withdrawal activity, and six monthly average balances |

Data notes:
- Rows are repeated snapshots: each customer appears several times (4 in train, 3 in test), with the same profile but different activity and label.

- The order of the months is `m1` is the most recent .

## 3. Approach

1. **Data validation:** schema, ranges, missing values, duplicates and logical consistency (for example a value above zero with zero transactions).
2. **Cleaning decisions and exploratory analysis**, with interpretation under each chart.
3. **Feature engineering, encoding and scaling:** one-hot encoding for categories, four scalers compared (Standard, MinMax, Robust, Power Transformer).
4. **Six models** compared with the same 5-fold stratified cross-validation on PR-AUC: Logistic Regression, Decision Tree, Random Forest, Gradient Boosting, XGBoost and LightGBM.
5. **Hyperparameter tuning** of LightGBM, XGBoost and Random Forest with `RandomizedSearchCV`.
6. **Imbalance handling:** six options compared (no handling, class weights, random over-sampling, random under-sampling, SMOTE, SMOTE with under-sampling).
7. **Threshold selection** from out-of-fold training predictions only, never from the hold-out set.
8. **Evaluation** on a hold-out set of 8,000 customers (1,200 stressed): confusion matrices, precision, recall, F1, ROC-AUC, PR-AUC, ROC and precision-recall curves, and feature importance.
9. **Business interpretation**, limitations and next steps.

## 4. Results

### Model comparison (hold-out set, default settings, cut-off 0.5)

| Model | CV PR-AUC | Hold-out PR-AUC | ROC-AUC | F1 | Precision | Recall |
|---|---|---|---|---|---|---|
| **LightGBM** | **0.613** | **0.584** | **0.861** | 0.528 | 0.418 | 0.716 |
| XGBoost | 0.589 | 0.555 | 0.853 | 0.524 | 0.414 | 0.713 |
| Random Forest | 0.520 | 0.512 | 0.805 | 0.313 | 0.781 | 0.196 |
| Gradient Boosting | 0.524 | 0.474 | 0.817 | 0.144 | 0.772 | 0.079 |
| Logistic Regression | 0.380 | 0.355 | 0.753 | 0.403 | 0.283 | 0.699 |
| Decision Tree | 0.297 | 0.295 | 0.690 | 0.349 | 0.242 | 0.625 |

Random Forest and Gradient Boosting score poorly on F1 at 0.5 because they flag very few customers at that cut-off. Their ranking quality (PR-AUC) is much better than their F1 suggests.

### Tuning

| Model | Default CV PR-AUC | Tuned CV PR-AUC | Change |
|---|---|---|---|
| LightGBM | 0.613 | **0.619** | +0.006 |
| XGBoost | 0.589 | 0.603 | +0.014 |
| Random Forest | 0.520 | 0.477 | -0.044 |

The tuned Random Forest was worse than the default, so the default was kept. Tuned LightGBM was selected as the final model.

### Final model: tuned LightGBM (hold-out set, cut-off 0.5)

| Metric | Value |
|---|---|
| ROC-AUC | **0.869** |
| PR-AUC | **0.605** (4.0 times the 0.15 random baseline) |
| Recall (stressed customers caught) | 70% (844 of 1,200) |
| Precision (flags that are correct) | 45% |
| Stressed customers missed | 356 |
| False alarms | 1,027 |

Per 1,000 customers (about 150 stressed): the model flags 234, finds 105 stressed customers, misses 45, and raises 128 false alarms. Flagged customers are **3 times more likely to be stressed** than customers chosen at random.

### Imbalance handling (LightGBM, 3-fold CV, cut-off 0.5)

| Method | PR-AUC | F1 | Recall | Precision | Balanced accuracy |
|---|---|---|---|---|---|
| None | 0.615 | 0.369 | 0.237 | 0.834 | 0.614 |
| Class weight | 0.600 | 0.541 | 0.735 | 0.428 | 0.781 |
| Random over-sampling | 0.597 | 0.541 | 0.726 | 0.431 | 0.778 |
| Random under-sampling | 0.571 | 0.508 | 0.775 | 0.378 | 0.775 |
| SMOTE + under-sampling | 0.549 | 0.343 | 0.222 | 0.746 | 0.605 |
| SMOTE | 0.541 | 0.263 | 0.157 | 0.807 | 0.575 |

The imbalance methods mainly shift the balance between catching customers and false alarms; they do not improve ranking quality. Class weighting performed as well as random over-sampling and is the simplest, so it was kept. SMOTE performed worst.

### Choosing the cut-off

The right cut-off is a business decision. A stricter cut-off (the F1-optimal 0.619 on the default model) flags about 152 customers per 1,000 with 55% precision but catches only 56% of stressed customers. The standard 0.5 cut-off finds more (70% recall) with more false alarms. 

### What drives the predictions

The most important features are the **six monthly average balances**, followed by **monthly deposit totals** and **money received**. Withdrawals, transfers and demographics matter much less, and income (ARPU) has almost no link to stress. The only categorical feature with a clear effect is customer segment (high-value about 19% stressed, low-value 17%, medium-value 13%).

## 5. Executive summary 

**The question.** Can we spot customers who are about to run short of cash 30 days early, so the company can help before they leave or miss payments?

**What we found.**
- The best method, LightGBM, finds stressed customers about **87 times in 100** when asked to pick the riskier of a stressed and a healthy customer, and is **four times better than guessing** on precision.
- At its standard setting it catches **7 in 10 stressed customers**. About **45%** of the customers it flags are truly stressed, three times better than contacting people at random.
- What it watches is **balance history and money coming in**, not spending or income.
- Simple methods are not enough, and inventing synthetic customers (SMOTE) made results worse.

**What we recommend.**
1. **Pilot before a full launch**: test on half the flagged customers in one region and measure who stays.
2. **Choose the cut-off by cost**: a more generous setting if messages are cheap, a stricter one if false alarms overwhelm the team.
3. **Target by behaviour, not by income**, with extra attention to the high-value segment.
4. **Score customers regularly** and refresh the model monthly.
5. **Improve the data**: confirm month order, add more history, record campaign outcomes.

## 6. Limitations and next steps

**Limitations**
- At the standard setting, more than half of flagged customers are false alarms.
- Results come from a hold-out slice of the same labelled data. The 30,000-record test file has no labels, so it could not be scored here.
- Each customer appears in several rows. A split by customer (not by row) is recommended to confirm that results carry over to new customers.
- The model shows association, not cause.
- The assumed costs of a missed customer and a false alarm must be replaced with the company's real figures.


**Next steps**
- Validate with a grouped-by-customer split.
- Pilot with a controlled A/B test and measure retention.
- Add longer history and customer-level information.
- Confirm results with permutation importance and calibrate probabilities.

## 7. Repository contents

| File | Description |
|---|---|
| `README.md` | This file |
| `[01_business_problem.ipynb]` | The business problem |
| `[02_data_cleaning.ipynb]`| Data Cleaning and Validation |
| `[03_exploratory_data_analysis.ipynb]` | Exploratory Data Analysis |
| `[04_feature_engineering.ipynb]` | Feature engineering |
| `05_Models.ipynb` | Modelling, tuning, imbalance handling, evaluation and executive summary |
| `06_Executive_summary.ipynb` | Executive Summary |
| `requirements.txt` | Python packages needed |

