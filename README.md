# Heart Disease Prediction

Can clinical measurements predict whether a person has heart disease? This project answers the question with a logistic regression evaluated by nested cross-validation.

➡️ **[Open the notebook](heart_disease_prediction.ipynb)** (written in German)

## Result

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Baseline (always predict "healthy") | 54.1 % | – | 0 % | 0 % |
| Logistic regression | **83.8 % ± 7.5** | 85.5 % ± 8.9 | 78.5 % ± 10.6 | 81.5 % ± 8.6 |

Mean ± standard deviation over the 10 outer folds. Recall is the weakest metric: on average, a bit more than one in five patients with heart disease is missed.

![Accuracy per outer fold compared with the baseline](images/accuracy.png)

The spread between folds is noticeable, which is expected with about 30 test patients per fold.

## Data

[Heart Disease dataset](https://archive.ics.uci.edu/dataset/45/heart+disease) from the UCI Machine Learning Repository (Cleveland): 303 patients, 13 features. 164 are healthy, 139 have heart disease (severity levels 1–4 merged into one class).

Patients with heart disease tend to reach a lower maximum heart rate and show a stronger ST depression. The groups overlap, so no single feature is enough.

![Maximum heart rate and ST depression by disease status](images/features.png)

## Approach

1. **Exploration:** distributions, correlations and group comparisons
2. **Preprocessing:** a scikit-learn pipeline (imputation, standardisation, one-hot encoding), fitted on training data only to avoid data leakage
3. **Model selection:** nested cross-validation (10 outer, 5 inner folds) over regularisation strength, L1/L2 penalty and class weighting
4. **Final model:** hyperparameter search and training on all data

## What drives the prediction

![Coefficients of the final model](images/coefficients.png)

The number of affected major vessels (`ca`), chest pain type 4 (`cp_4.0`), male sex and the thalassemia test result (`thal_7.0`) have the largest coefficients.

Magnitudes are only partly comparable: numeric features are standardised, categorical ones are 0/1 encoded relative to a dropped category. The coefficients describe associations, not causes.

## Limitations

- The dataset is small and comes from a single clinic, so the results may not transfer to other populations.
- For a medical application, recall matters most, because missing a sick patient is the more serious error. Hyperparameters were selected by accuracy, so recall was not specifically optimised.

## Run it

Requires Python 3.12 or newer.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook heart_disease_prediction.ipynb
```

The data is downloaded from UCI when the notebook runs.

## Citation

Janosi, A., Steinbrunn, W., Pfisterer, M. & Detrano, R.: Heart Disease, UCI Machine Learning Repository, licensed under CC BY 4.0.
