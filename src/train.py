import os
import pandas as pd
import joblib
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
import mlflow

ROOT = Path("/content/ticketrouter")
TRAIN_FILE = ROOT / "data/processed/train.csv"
TEST_FILE = ROOT / "data/processed/test.csv"
MODEL_DIR = ROOT / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

TRACKING_URI = "sqlite:////content/drive/MyDrive/TicketRouter-FDE/mlflow/mlflow.db"
mlflow.set_tracking_uri(TRACKING_URI)
mlflow.set_experiment("ticket-router")

def main():
    train_df = pd.read_csv(TRAIN_FILE)
    test_df = pd.read_csv(TEST_FILE)

    X_train, y_train = train_df["text"], train_df["queue"]
    X_test, y_test = test_df["text"], test_df["queue"]

    max_features = 2000
    C = 1.0

    with mlflow.start_run(run_name="lr-tfidf-baseline"):
        vectorizer = TfidfVectorizer(max_features=max_features)
        X_train_vec = vectorizer.fit_transform(X_train)
        X_test_vec = vectorizer.transform(X_test)

        model = LogisticRegression(C=C, random_state=42, max_iter=1000)
        model.fit(X_train_vec, y_train)

        predictions = model.predict(X_test_vec)
        acc = accuracy_score(y_test, predictions)
        report = classification_report(y_test, predictions, output_dict=True)

        mlflow.log_param("model_type", "LogisticRegression")
        mlflow.log_param("max_features", max_features)
        mlflow.log_param("C", C)
        mlflow.log_metric("accuracy", acc)
        mlflow.log_metric("macro_f1", report["macro avg"]["f1-score"])

        joblib.dump(vectorizer, MODEL_DIR / "vectorizer.pkl")
        joblib.dump(model, MODEL_DIR / "model.pkl")

        mlflow.log_artifact(str(MODEL_DIR / "vectorizer.pkl"), artifact_path="model")
        mlflow.log_artifact(str(MODEL_DIR / "model.pkl"), artifact_path="model")

        print("Training finished successfully!")
        print(f"Accuracy: {acc:.4f}")
        print(f"Macro F1: {report['macro avg']['f1-score']:.4f}")

if __name__ == "__main__":
    main()
