from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_FILE = PROJECT_DIR / "data" / "Telco-Customer-Churn.csv"
OUTPUT_DIR = PROJECT_DIR / "outputs"


def main():
    print("Loading customer data...")
    data = pd.read_csv(DATA_FILE)

    # Convert TotalCharges to numbers; blank values become missing values.
    data["TotalCharges"] = pd.to_numeric(data["TotalCharges"], errors="coerce")
    data = data.dropna(subset=["TotalCharges", "Churn"]).copy()

    # Keep customer IDs for the output file, but do not use them as model features.
    customer_ids = data["customerID"]
    y = data["Churn"]
    X = data.drop(columns=["customerID", "Churn"])

    numeric_columns = [
        "SeniorCitizen",
        "tenure",
        "MonthlyCharges",
        "TotalCharges",
    ]
    categorical_columns = [
        column for column in X.columns if column not in numeric_columns
    ]

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numeric_columns),
            ("categorical", categorical_pipeline, categorical_columns),
        ]
    )

    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                LogisticRegression(max_iter=1000, class_weight="balanced"),
            ),
        ]
    )

    X_train, X_test, y_train, y_test, ids_train, ids_test = train_test_split(
        X,
        y,
        customer_ids,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    print("Training logistic regression model...")
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    churn_probabilities = model.predict_proba(X_test)[
        :, list(model.named_steps["classifier"].classes_).index("Yes")
    ]

    y_test_binary = y_test.map({"No": 0, "Yes": 1})

    metrics = {
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(y_test, predictions, pos_label="Yes"),
        "Recall": recall_score(y_test, predictions, pos_label="Yes"),
        "F1 score": f1_score(y_test, predictions, pos_label="Yes"),
        "ROC AUC": roc_auc_score(y_test_binary, churn_probabilities),
    }

    OUTPUT_DIR.mkdir(exist_ok=True)

    # Save evaluation metrics and a detailed classification report.
    pd.Series(metrics, name="Score").to_csv(OUTPUT_DIR / "model_metrics.csv")

    report = classification_report(
        y_test,
        predictions,
        labels=["No", "Yes"],
        target_names=["Stayed", "Churned"],
        zero_division=0,
    )
    (OUTPUT_DIR / "classification_report.txt").write_text(report, encoding="utf-8")

    # Save actual and predicted churn outcomes for the test customers.
    results = pd.DataFrame(
        {
            "customerID": ids_test.to_numpy(),
            "Actual_Churn": y_test.to_numpy(),
            "Predicted_Churn": predictions,
            "Churn_Probability": churn_probabilities.round(4),
        }
    )
    results.to_csv(OUTPUT_DIR / "churn_predictions.csv", index=False)

    # Save a confusion matrix chart.
    matrix = confusion_matrix(y_test, predictions, labels=["No", "Yes"])
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Stayed", "Churned"],
        yticklabels=["Stayed", "Churned"],
    )
    plt.title("Customer Churn: Actual vs Predicted")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "confusion_matrix.png", dpi=150)
    plt.close()

    print(f"\nCustomers analyzed: {len(data):,}")
    print(f"Churn rate: {(y == 'Yes').mean():.1%}")
    print("\nModel metrics:")
    for name, score in metrics.items():
        print(f"{name}: {score:.3f}")

    print(f"\nResults saved in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()