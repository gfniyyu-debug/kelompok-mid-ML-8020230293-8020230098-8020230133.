import mlflow
import mlflow.sklearn
import pandas as pd
import requests
import joblib

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report
)

# =========================
# DOWNLOAD DATASET
# =========================
url = "https://data.mendeley.com/public-files/datasets/7m58kxs742/files/4d57de6a-a140-4607-bf38-146899f1a723/file_downloaded"
file_name = "Preprocessed_Balanced_dataset.csv"

response = requests.get(url)

if response.status_code == 200:
    with open(file_name, "wb") as f:
        f.write(response.content)
    print("Dataset berhasil diunduh")
else:
    raise Exception("Gagal mengunduh dataset")

# =========================
# LOAD DATASET
# =========================
df = pd.read_csv(file_name)

# Encode categorical columns
for col in df.columns:
    if df[col].dtype == "object":
        df[col] = LabelEncoder().fit_transform(
            df[col].astype(str)
        )

target_col = "Label"

X = df.drop(columns=[target_col])
y = df[target_col]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    stratify=y,
    random_state=42
)

# =========================
# LOAD MODEL TERBAIK
# =========================
model = joblib.load("pipeline_terbaik.pkl")

# =========================
# PREDIKSI
# =========================
y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(
    y_test,
    y_pred,
    average="macro"
)

recall = recall_score(
    y_test,
    y_pred,
    average="macro"
)

f1 = f1_score(
    y_test,
    y_pred,
    average="macro"
)

report = classification_report(
    y_test,
    y_pred
)

# =========================
# MLFLOW
# =========================
mlflow.set_experiment(
    "Intrusion_Detection_RF"
)

with mlflow.start_run(
    run_name="Pipeline_Terbaik"
):

    mlflow.log_metric(
        "accuracy",
        accuracy
    )

    mlflow.log_metric(
        "precision_macro",
        precision
    )

    mlflow.log_metric(
        "recall_macro",
        recall
    )

    mlflow.log_metric(
        "f1_macro",
        f1
    )

    with open(
        "classification_report.txt",
        "w"
    ) as f:
        f.write(report)

    mlflow.log_artifact(
        "classification_report.txt"
    )

    mlflow.sklearn.log_model(
        sk_model=model,
        artifact_path="model"
    )

    print("Accuracy :", accuracy)
    print("Precision:", precision)
    print("Recall   :", recall)
    print("F1 Score :", f1)

print("MLflow tracking selesai.")