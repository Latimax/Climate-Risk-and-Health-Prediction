# Incubator Hub Data Science and Machine Learning
## Climate Risk and Health Prediction

A machine learning project that predicts whether a death in Uganda is climate-sensitive, using each person's age, gender, location, date of death, and daily weather readings.

Built as a capstone project for the Incubator Hub Data Science and Machine Learning programme.

## Project Overview

Accurate predictions can help public health officers identify the groups most at risk and plan medical services and community alerts during extreme weather.

**Target variable:** `is_climate_sensitive` (`1` = climate-sensitive, `0` = not climate-sensitive)

## Data

| File | Rows | Columns | Description |
|------|------|---------|-------------|
| `Train (1).csv` | 3,146 | 13 | Training records (2007 to 2022) with the target variable |
| `Test.csv` | 1,030 | 12 | Test records without the target variable |

Neither file has missing values or duplicate rows. In the training set, about 65.1% of recorded deaths are climate-sensitive and 34.9% are not climate-sensitive.

**Main input features:** `age`, `gender`, `zone` (Rural or Peri-urban), `location`, `latitude`, `longitude`, `deathdate`, `avg_temperature`, `max_temperature`, `min_temperature`, and `precipitation`.

## Approach

1. **Data quality checks:** Confirmed shapes, data types, missing values, duplicates, and summary statistics.
2. **Exploratory data analysis:** Examined how age, temperature, zone, gender, and location relate to the outcome.
3. **Feature engineering:** Extracted month and year of death, a wet/dry season flag, age bands, and daily temperature range (`max_temperature - min_temperature`).
4. **Preprocessing:** One-hot encoded categorical columns, scaled all numeric features on the training split, and held out 20% of the training data (stratified) for validation.
5. **Model comparison:** Trained Logistic Regression, depth-regularised Random Forest, and Gradient Boosting (`HistGradientBoostingClassifier`).
6. **Tuning and ensembling:** Tuned Gradient Boosting hyperparameters with 5-fold cross-validation (`GridSearchCV`) and combined all three models in a Soft-Voting Ensemble.
7. **Interpretation:** Used permutation importance on the validation set to check which features drive the predictions.
8. **Final predictions:** Retrained the final ensemble on the full training dataset and generated `Submission.csv`.

## Results

Validation set performance:

| Model | Accuracy | Macro F1 | ROC-AUC |
|-------|----------|----------|---------|
| Logistic Regression | 0.765 | 0.724 | 0.835 |
| Random Forest | 0.752 | 0.710 | 0.832 |
| Gradient Boosting | 0.764 | 0.724 | 0.838 |
| **Soft-Voting Ensemble (Final)** | **0.771** | **0.730** | **0.842** |

Controlling tree depth improved Random Forest (`0.811` to `0.832` ROC-AUC) and Gradient Boosting (`0.812` to `0.838` ROC-AUC) by reducing overfitting, and combining the three models in a soft-voting ensemble gave the strongest overall score across all three metrics.

**Key findings:**
- **Age is the strongest predictor:** About 83% of deaths under age 5 were climate-sensitive, compared with about 29% of deaths over age 60.
- **Year of death is the second strongest feature:** The share of climate-sensitive deaths shifts noticeably across years, which may reflect public health interventions or changes in cause-of-death recording over time.
- **Single-day weather is a weak standalone signal:** Daily average temperature overlaps heavily between both groups, suggesting lagged multi-week rainfall and temperature data (such as the schema in `downloaded_climate_features_data_dictionary.csv`) would add useful context in future work.

## Getting Started

Install the required Python libraries:

```bash
pip install pandas numpy scikit-learn matplotlib seaborn
```

Open `Climate-Risk-and-Health-Prediction.ipynb` in Jupyter or VS Code and run all cells from top to bottom. Running the final section writes the test predictions to `Submission.csv`.

## Repository Structure

```text
.
├── Climate-Risk-and-Health-Prediction.ipynb         # Full analysis and modelling notebook
├── Project Description.docx                         # Project brief
├── data_dictionary.csv                              # Column descriptions for the main dataset
├── downloaded_climate_features_data_dictionary.csv  # Dictionary of external climate features
├── Train (1).csv                                    # Training data
├── Test.csv                                         # Test data
├── Submission.csv                                   # Predictions for the test set
└── README.md                                        # Project documentation
```
