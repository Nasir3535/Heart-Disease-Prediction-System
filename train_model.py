"""Train and evaluate the heart disease Random Forest model."""

from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score


PROJECT_DIR = Path(__file__).resolve().parent
DATA_PATH = PROJECT_DIR / "heart.csv"
MODEL_PATH = PROJECT_DIR / "heart_model.pkl"
FEATURES = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal",
]
TARGET = "target"


def main() -> None:
    data = pd.read_csv(DATA_PATH)
    missing = set(FEATURES + [TARGET]) - set(data.columns)
    if missing:
        raise ValueError(f"heart.csv is missing required columns: {sorted(missing)}")

    data = data[FEATURES + [TARGET]].dropna()
    X = data[FEATURES]
    y = data[TARGET].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    model = RandomForestClassifier(
        n_estimators=200, random_state=42, class_weight="balanced"
    )
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)

    joblib.dump(model, MODEL_PATH)
    print(f"Test accuracy: {accuracy:.1%}")
    print(f"Saved model to: {MODEL_PATH}")


if __name__ == "__main__":
    main()
