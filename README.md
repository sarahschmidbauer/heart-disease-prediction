# Heart Disease Prediction

Can clinical measurements predict whether a person has heart disease? This project answers the question with a logistic regression evaluated by nested cross-validation.

## Data

[Heart Disease dataset](https://archive.ics.uci.edu/dataset/45/heart+disease) from the UCI Machine Learning Repository (Cleveland): 303 patients, 13 features.

| Feature | Meaning | Type |
|---|---|---|
| `age` | Age in years | numeric |
| `trestbps` | Resting blood pressure | numeric |
| `chol` | Cholesterol | numeric |
| `thalach` | Maximum heart rate achieved | numeric |
| `oldpeak` | ST depression induced by exercise | numeric |
| `sex` | Sex (0 = female, 1 = male) | binary |
| `fbs` | Fasting blood sugar above 120 mg/dl | binary |
| `exang` | Exercise-induced angina | binary |
| `cp` | Chest pain type (1–4) | categorical |
| `restecg` | Resting ECG result (0–2) | categorical |
| `slope` | Slope of the peak exercise ST segment (1–3) | categorical |
| `ca` | Number of major vessels colored by fluoroscopy (0–3) | categorical |
| `thal` | Thalassemia test result (3, 6, 7) | categorical |

**Label:** the original target `num` gives the severity of heart disease (0 = healthy, 1–4 = increasing severity). It was converted to a **binary label**: 0 = healthy, 1–4 merged into 1 = heart disease. This gives 164 healthy patients and 139 with heart disease, so the classes are fairly balanced.

Patients with heart disease tend to reach a lower maximum heart rate and show a stronger ST depression. The groups overlap, so neither feature separates them completely on its own.

![Maximum heart rate and ST depression by disease status](images/features.png)

## Approach

1. **Exploration:** distributions, correlations and group comparisons
2. **Preprocessing:** a scikit-learn pipeline (imputation, standardisation, one-hot encoding), fitted on training data only to avoid data leakage. Only `ca` (4) and `thal` (2) have missing values.
3. **Model selection:** nested cross-validation (10 outer, 5 inner folds) over regularisation strength, L1/L2 penalty and class weighting. The inner loop selects the hyperparameters, the outer loop estimates performance on data that took no part in the selection.
4. **Final model:** hyperparameter search and training on all data

## Result

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Baseline (always predict "healthy") | 54.1 % | – | 0 % | 0 % |
| Logistic regression | **83.8 % ± 7.5** | 85.5 % ± 8.9 | 78.5 % ± 10.6 | 81.5 % ± 8.6 |

Mean ± standard deviation over the 10 outer folds. Each fold contains about 30 test patients. Recall is the weakest metric: on average, a bit more than one in five patients with heart disease is missed.

![Accuracy per outer fold compared with the baseline](images/accuracy.png)

### What drives the prediction

![Coefficients of the final model](images/coefficients.png)

The number of major vessels colored by fluoroscopy (`ca`), chest pain type 4 (`cp_4.0`), male sex and the thalassemia test result (`thal_7.0`) have the largest coefficients.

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
```


