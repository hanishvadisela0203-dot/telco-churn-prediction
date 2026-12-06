# Telco Customer Churn Prediction

A machine learning project that uses customer account information to classify whether a customer churned. It uses IBM’s [Telco Customer Churn sample dataset](https://github.com/IBM/telco-customer-churn-on-icp4d).

## Project workflow

- Convert `TotalCharges` to numeric values and remove rows where it is blank.
- Split the data into training and test sets, keeping the churn proportions similar.
- Prepare numeric and categorical features in a scikit-learn pipeline.
- Train a class-weighted logistic regression model.
- Save test predictions, evaluation metrics, a classification report, and a confusion matrix.

## Results

The model analyzed **7,032 customers**. The churn rate in the cleaned data was **26.6%**.

| Metric | Score |
|---|---:|
| Accuracy | 0.726 |
| Precision | 0.490 |
| Recall | 0.797 |
| F1 score | 0.607 |
| ROC AUC | 0.835 |

The model identified 298 churners in the test set and missed 76. It also flagged 310 customers who stayed as potential churners. This reflects a tradeoff: the model catches many churners, but some alerts are incorrect.

![Confusion matrix showing actual and predicted churn](outputs/confusion_matrix.png)

## Project files

- `data/Telco-Customer-Churn.csv` — IBM sample dataset
- `src/churn_prediction.py` — data preparation, model training, evaluation, and chart generation
- `outputs/churn_predictions.csv` — actual and predicted churn with churn probabilities for test customers
- `outputs/model_metrics.csv` — model metric scores
- `outputs/classification_report.txt` — precision, recall, and F1 by class
- `outputs/confusion_matrix.png` — actual versus predicted churn chart

## Run the project

From the project folder in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe src\churn_prediction.py