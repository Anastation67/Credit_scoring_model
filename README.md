# Application Credit Scoring — HSE course project (2023)

**Question:** how well can standard models predict loan default from a bank's application data?

**Data:** [Home Credit Default Risk](https://www.kaggle.com/competitions/home-credit-default-risk/data) (Kaggle): 307,511 applications, joined with aggregated credit-bureau and previous-application features. The data is not included here; download it from Kaggle. `EDA_full___finall.ipynb` builds the aggregated tables (`new_bureau.csv`, `prev.csv`) and the preprocessed file the model notebooks read.

**Approach:** cleaning and feature engineering (bureau and previous-loan aggregates, age buckets, outlier removal, 210,843 rows after cleaning), then logistic regression, KNN, LDA/QDA and gradient boosting (scikit-learn, CatBoost), on raw and class-balanced data.

## Results

| Model | ROC-AUC (raw data) |
|---|---|
| Logistic regression | ≈0.71 |
| Gradient boosting (scikit-learn) | 0.730 |
| **CatBoost** | **0.737** |

The target is imbalanced (about 8% defaults), so plain accuracy (≈0.92) is not informative; at the default threshold CatBoost's balanced accuracy is only 0.51, so the threshold would need tuning before any use.

**Note on the balanced-data scores:** the presentation also shows ROC-AUC ≈0.96 for CatBoost on balanced data. That number is not reliable: the balanced set kept a row-index column and was sampled with `head()`, which lets the model pick up the label from row order. The honest result is ≈0.74.

## Files

| File | What it is |
|---|---|
| `EDA_full___finall.ipynb` | EDA, cleaning, feature aggregation |
| `LogReg _ KNN.ipynb` | Logistic regression and KNN, with and without PCA |
| `LDA_and_QDA.ipynb` | LDA and QDA |
| `Gradbost.ipynb` | Gradient boosting and CatBoost |
| `credit_scoring_presentation.pdf` | Project presentation |

Team course project (3 students), "Data Analysis in Business", HSE.

**Stack:** Python · pandas · scikit-learn · CatBoost · matplotlib
