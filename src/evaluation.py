import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)


def evaluate_model(model, X_test, y_test, model_name: str):
    y_pred = model.predict(X_test)

    metrics = {
        "model": model_name,
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1_score": f1_score(y_test, y_pred),
        "confusion_matrix": confusion_matrix(y_test, y_pred)
    }

    return metrics, y_pred


def extract_misclassified(X_text, y_true, y_pred):
    df = pd.DataFrame({
        "review": X_text,
        "true_label": y_true.values,
        "predicted_label": y_pred
    })

    return df[df["true_label"] != df["predicted_label"]]
