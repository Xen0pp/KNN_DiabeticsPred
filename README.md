
# K-Nearest Neighbors (KNN) — Diabetes Classification

 K-Nearest Neighbors on the PIMA-style diabetes dataset (`diabetes.csv`). This repository contains a Jupyter Notebook (`KNNDiabetes.ipynb`) that walks through exploratory data analysis (EDA), preprocessing, model training with scikit-learn's KNeighborsClassifier, and simple model selection by sweeping over k.

---

## Table of contents

- Overview
- Dataset
- Notebook overview
- Quickstart (run locally)
- Reproduce (detailed steps)
- Methodology
- Notes on preprocessing & missing values
- Dependencies
- Contributing
- License

---

## Project overview

This repo demonstrates a straightforward machine learning workflow for binary classification of diabetes presence using K-Nearest Neighbors. The notebook is pedagogical and intended for learning and experimentation: EDA (plots), basic preprocessing (standardization), model training, and a simple hyperparameter sweep for the number of neighbors (k).

## Dataset

The dataset file `diabetes.csv` is included in the repo. It is a PIMA-type diabetes dataset with the following columns:

| Column | Description |
|---|---|
| Pregnancies | Number of times pregnant |
| Glucose | Plasma glucose concentration |
| BloodPressure | Diastolic blood pressure (mm Hg) |
| SkinThickness | Triceps skin fold thickness (mm) |
| Insulin | 2-Hour serum insulin (mu U/ml) |
| BMI | Body mass index (weight in kg/(height in m)^2) |
| DiabetesPedigreeFunction | Diabetes pedigree function |
| Age | Age (years) |
| Outcome | Class label (0 = negative, 1 = positive) |

Notes:
- Some fields use `0` to represent missing values (e.g., `Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`, `BMI`), which is typical for some PIMA dataset variants. The notebook demonstrates awareness of this and uses standard scaling; you may want to handle zeros explicitly in preprocessing (see 'Notes on preprocessing').

## Notebook overview

File: `KNNDiabetes.ipynb`

Main steps inside the notebook:

1. Importing libraries (pandas, numpy, matplotlib, seaborn, scikit-learn)
2. Loading dataset: `pd.read_csv('diabetes.csv')`
3. EDA: histograms (e.g., Glucose by Outcome), pairplot, and a correlation heatmap
4. Split features / labels: X = data.drop('Outcome'), y = data['Outcome']
5. Train/test split: `train_test_split(X, y, test_size=0.2)`
6. Manual standardization using training mean/std (the notebook shows this and also includes commented-out StandardScaler usage)
7. Train KNeighborsClassifier with `algorithm='brute'` and default k=5 and print accuracy
8. Sweep k from 1 to 99, collect accuracy on the test set and plot accuracy for first 20 k values

## Quickstart (run locally)

1. (Optional) Create and activate a virtual environment.

2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Start Jupyter and open the notebook:

```bash
jupyter notebook KNNDiabetes.ipynb
```

4. Run the notebook cells top-to-bottom. The notebook prints an accuracy for the chosen k and displays a plot of accuracy vs k for the first 20 values.

## Reproduce (detailed)

If you prefer to run the model as a small script (adapted from the notebook), here is a minimal example you can paste into a file `run_knn.py`:

```python
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

# Load
data = pd.read_csv('diabetes.csv')
X = data.drop(columns=['Outcome'])
y = data['Outcome']

# Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Simple standardization using training stats
u = X_train.mean(axis=0)
std = X_train.std(axis=0)
X_train = (X_train - u) / std
X_test = (X_test - u) / std

# Train KNN
k = 5
clf = KNeighborsClassifier(n_neighbors=k, algorithm='brute')
clf.fit(X_train, y_train)
pred = clf.predict(X_test)
print('Accuracy:', accuracy_score(y_test, pred))
```

Run it with:

```bash
python run_knn.py
```

Note: results vary by random train/test split; to make results reproducible, pass `random_state` to `train_test_split` as shown above.

## Methodology and choices

- Model: K-Nearest Neighbors (scikit-learn `KNeighborsClassifier`). The notebook sets `algorithm='brute'` which is simple and deterministic for small datasets.
- Preprocessing: standardization (zero mean, unit variance). The notebook demonstrates both manual standardization and shows commented StandardScaler usage.
- Model selection: a simple loop over k (1..99) and plotting the accuracy for early k values to choose a reasonable neighbor count.

## Notes on preprocessing & missing values

- Several numeric features in the dataset contain `0` which often indicates missing measurements (for example, `Glucose`, `SkinThickness`, `Insulin`, `BMI`). Consider these common strategies:
  - Replace zeros with NaN and impute (mean/median/kNN imputation).
  - Drop rows with missing critical values (if dataset is large enough).
  - Use domain-informed thresholds to treat zeros as valid or invalid depending on the feature.
- Standardization should be computed from the training set only and applied to test data (the notebook follows this rule).

## Dependencies

Install via the included `requirements.txt`. The core packages used in the notebook are:

- pandas
- numpy
- matplotlib
- seaborn
- scikit-learn
- jupyter

See `requirements.txt` for an exact list.

## Contributing

If you'd like to improve this repo:

1. Fork and create a branch for your feature.
2. Add tests or additional notebooks demonstrating improvements (e.g., hyperparameter tuning with cross-validation, imputation strategies, feature engineering).
3. Open a pull request and describe the changes.

---

Enjoy exploring KNN on the diabetes dataset! 🚀
