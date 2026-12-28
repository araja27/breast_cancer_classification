# Breast Cancer Classification

[View the analysis notebook](breast_cancer_classification%283%29.ipynb)

How many malignant cases does each model miss, and how many benign cases does it flag? I compared six configurations of a decision tree, k-nearest neighbors (kNN) and logistic regression on the same 143 test cases.

**The most accurate model missed four malignant cases.** Standardized logistic regression achieved 96.50% accuracy and flagged just one benign case. The decision tree and unstandardized logistic regression each missed two malignant cases, but flagged 11 and four benign cases, respectively. The unstandardized fit did not converge, so its results are provisional.

## Test results

The test set contained 53 malignant and 90 benign cases. Precision, recall and F1 refer to the malignant class. False negatives count missed malignant cases. False positives count benign cases classified as malignant. Bold values mark the best result in each column.

| Model | Accuracy | Precision | Recall | F1 Score | False Negatives | False Positives |
|:---|---:|---:|---:|---:|---:|---:|
| Decision Tree | 90.91% | 82.26% | **96.23%** | 0.887 | **2** | 11 |
| Euclidean kNN | 93.71% | 89.29% | 94.34% | 0.917 | 3 | 6 |
| Manhattan kNN | 94.41% | 90.91% | 94.34% | 0.926 | 3 | 5 |
| Distance-Weighted Euclidean kNN | 93.71% | 89.29% | 94.34% | 0.917 | 3 | 6 |
| Logistic Regression (Unstandardized) | 95.80% | 92.73% | **96.23%** | 0.944 | **2** | 4 |
| Logistic Regression (Standardized) | **96.50%** | **98.00%** | 92.45% | **0.951** | 4 | **1** |

I prioritized recall because I assumed that missing a malignant case carries a higher cost than incorrectly flagging a benign case. Among the kNN models, Manhattan distance produced the fewest false positives while detecting the same 50 malignant cases as both Euclidean models.

## Data and methods

The [Wisconsin Diagnostic Breast Cancer dataset](https://doi.org/10.24432/C5DW2B) from the UCI Machine Learning Repository contains 569 samples, including 357 benign and 212 malignant cases.

1. I checked for missing values, reviewed summary statistics and plotted correlations among the 30 measurements. I excluded the sample ID from modeling.
2. I removed 10 predictors whose absolute correlation with an earlier predictor exceeded 0.90, leaving 20 predictors.
3. I used a stratified 75/25 split with `random_state=0` for all six configurations, giving 426 training cases and 143 test cases.
4. I fitted `StandardScaler` on the training data for all three kNN models and the standardized logistic regression model. Each kNN model used three neighbors.

## Limitations

- The correlation filter used the full dataset before the split, so the test cases influenced predictor selection. A stronger evaluation would repeat feature selection and scaling within each training fold of stratified cross-validation.
- The unstandardized logistic regression model reached its 100-iteration limit. Its coefficients and predictions may change if the solver runs longer or the software environment changes.
- Each missed malignant case changes recall by about 1.89 percentage points on this split. These results describe an educational analysis and do not establish clinical performance.

## Run the notebook

Install the Python dependencies in your environment and start JupyterLab.

```bash
python -m pip install jupyterlab pandas numpy matplotlib seaborn scikit-learn
python -m jupyterlab
```

Open [the notebook](breast_cancer_classification%283%29.ipynb) with a Python 3 kernel and run all cells in order. The notebook loads the dataset directly from UCI, so an internet connection is required. The table above reflects the saved notebook outputs.
