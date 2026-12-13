# Incubator Hub Data Science and Machine Learning
## Climate Risk and Health Prediction in Uganda

A machine learning project predicting whether a recorded death in Uganda is **climate-sensitive** (`is_climate_sensitive`: `1` = climate-sensitive, `0` = not climate-sensitive), using demographic attributes, date of death, settlement zone, and multi-window weather dynamics.

Built as a capstone project for the Incubator Hub Data Science and Machine Learning programme.

---

## Project Overview

Accurate risk stratification helps public health officers identify the demographic groups and communities most vulnerable to climate-sensitive mortality (such as malaria, waterborne diarrhoeal illness, and acute respiratory/heat stress) and target early-warning interventions following multi-week weather anomalies.

## Data & Spatial Split Discovery

| File | Rows | Description |
|------|------|-------------|
| `Train (1).csv` | 3,146 | Training mortality records (2007–2022) across 39 locations with `is_climate_sensitive` |
| `Test.csv` | 1,030 | Held-out test mortality records (2007–2022) across 11 locations without the target |

- Neither file has missing values or duplicate rows (`65.07%` positive class in training data).
- **Spatial holdout structure:** `Train (1).csv` and `Test.csv` share **zero overlapping `(latitude, longitude)` coordinates**, and several test communities lie well outside the training coordinate distribution (down to `latitude = -0.590`). Evaluating models solely on a random 80/20 split overestimates real test performance, so we evaluate primarily with **5-Fold `StratifiedGroupKFold` grouped by `location`** alongside the 80/20 holdout benchmark.

---

## End-to-End Methodology

1. **Data Quality & Spatial Audit:** Verified schema integrity, class balance, temporal coverage, and coordinate separation between training and test villages.
2. **Exploratory Data Analysis:** Uncovered the sharp vulnerability split between infants (`age = 0`: `78.8%`) and toddlers (`age 1–2`: `93.6%–95.9%`), a **24.5 percentage-point `age × gender` gap** among adults aged `15–45` (`64.1%` Female vs. `39.6%` Male), non-linear multi-year shifts (2008–2022), and bimodal seasonal rainfall patterns.
3. **Domain-Driven Feature Engineering:**
   - Reconstructed **7-, 30-, and 90-day rolling temperature and rainfall histories** (`tavg_7d/30d/90d`, `rain_mean_7d/30d/90d`, `trange_30d`), **30-day anomalies**, and `log1p` rainfall transforms.
   - Replaced hard-coded wet/dry month cutoffs with **bimodal Fourier seasonal harmonics** (`sin`/`cos` of `day_of_year`).
   - Added fine epidemiological age bands, `log1p(age)`, neonatal/toddler indicators, and **`age × gender` interactions**, while dropping raw `latitude`/`longitude` to prevent spatial extrapolation on unseen villages.
4. **Leak-Free Preprocessing Pipelines:** Built `ColumnTransformer` + `Pipeline` workflows combining cubic `SplineTransformer` (`age`, `death_year`), `StandardScaler` on all numeric inputs (resolving the baseline `lbfgs` convergence failure), and `OneHotEncoder`.
5. **Model Comparison, Tuning & Ensembling:** Compared Baseline Logistic Regression, Spline Logistic Regression, Regularized Random Forest, Regularized HistGradientBoosting, and a **Tuned Soft-Voting Ensemble**, then optimised the classification probability threshold (`0.53`) strictly on out-of-fold predictions to maximise **Macro F1**.
6. **Model Interpretation:** Quantified end-to-end feature reliance using held-out permutation importance (`ROC-AUC` drop).

---

## Results

### 1. Primary Evaluation: 5-Fold Unseen-Location Group CV (`StratifiedGroupKFold` by `location`)

| Model | ROC-AUC | Macro F1 (`@0.50`) | Macro F1 (`@0.53` OOF-Tuned) | Accuracy (`@0.50`) |
|-------|---------|--------------------|------------------------------|--------------------|
| Baseline Logistic Regression *(Original)* | 0.7831 | 0.6935 | — | 0.7352 |
| Spline Logistic Regression *(Tuned)* | 0.8156 | 0.7184 | — | 0.7527 |
| Regularized Random Forest | 0.8173 | 0.7250 | — | 0.7527 |
| Regularized HistGradientBoosting *(Tuned)* | **0.8226** | 0.7186 | — | 0.7511 |
| **Tuned Soft-Voting Ensemble *(Final)*** | 0.8195 | **0.7246** | **0.7309** | **0.7578** |

### 2. Secondary Evaluation: Original 80/20 Stratified Holdout Split

| Model | ROC-AUC | Macro F1 | Accuracy |
|-------|---------|----------|----------|
| Baseline Logistic Regression *(Original)* | 0.8348 | 0.7244 | 0.7651 |
| Regularized HistGradientBoosting | **0.8420** | 0.7370 (`@0.50`) | 0.7730 |
| **Tuned Soft-Voting Ensemble *(Final)*** | 0.8401 | **0.7486** (`@0.53` leak-free) | **0.7730** (`0.7746` untuned) |

---

## Key Findings

- **Post-neonatal toddlers (`ages 1–3`) carry the highest climate risk:** `93.6%–95.9%` of deaths at ages `1–2` are climate-sensitive, compared with `78.8%` among infants under 1 year (`age = 0`) and `29.8%` among adults over 60.
- **Gender strongly modifies young-adult risk (`ages 15–45`):** `64.1%` of female deaths in this life stage are climate-sensitive vs. `39.6%` of male deaths, making `age × gender` a top-5 predictor in permutation importance.
- **Lagged 30- to 90-day weather outperforms single-day readings:** Rolling 30-day diurnal temperature range (`trange_30d`), 30-day log rainfall (`rain_log_30d`), 90-day mean rainfall (`rain_mean_90d`), and 30-day mean temperature (`tavg_30d`) all ranked ahead of same-day weather variables.

## Repository Structure

```text
.
├── Climate-Risk-and-Health-Prediction.ipynb         # Complete executed analysis & modelling notebook
├── Project Description.docx                         # Capstone project brief
├── data_dictionary.csv                              # Primary dataset column descriptions
├── downloaded_climate_features_data_dictionary.csv  # Reference schema for satellite climate features
├── Train (1).csv                                    # Training dataset (3,146 records)
├── Test.csv                                         # Test dataset (1,030 records)
├── Submission.csv                                   # Final ensemble predictions for Test.csv
└── README.md                                        # Project documentation
```

## Reproducing the Analysis

```bash
python -m pip install numpy pandas matplotlib seaborn scikit-learn
```

Open `Climate-Risk-and-Health-Prediction.ipynb` in Jupyter / VS Code with **Python 3.12+** (tested on **Python 3.15.0**, `scikit-learn 1.10.0`, `pandas 3.1.2`) and run all cells top-to-bottom to regenerate all figures and `Submission.csv`.
