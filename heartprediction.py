"""Train a heart-disease classifier from a labeled CSV and predict one patient."""

from __future__ import annotations

import argparse
import math
import re
import sys
from pathlib import Path
from typing import Final, Sequence

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


NUMERIC_FEATURES: Final = ("age", "trestbps", "chol", "thalach", "oldpeak")
CATEGORICAL_FEATURES: Final = (
    "sex",
    "cp",
    "fbs",
    "restecg",
    "exang",
    "slope",
    "ca",
    "thal",
)
FEATURES: Final = (
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal",
)
OPTIONAL_FEATURES: Final = ("oldpeak", "ca", "thal")
REQUIRED_FEATURES: Final = tuple(
    feature for feature in FEATURES if feature not in OPTIONAL_FEATURES
)

ALIASES: Final = {
    "chest_pain_type": "cp",
    "chestpaintype": "cp",
    "fasting_bs": "fbs",
    "fastingbs": "fbs",
    "fasting_blood_sugar": "fbs",
    "resting_ecg": "restecg",
    "restingecg": "restecg",
    "restingbp": "trestbps",
    "resting_blood_pressure": "trestbps",
    "cholesterol": "chol",
    "maxhr": "thalach",
    "max_heart_rate": "thalach",
    "maximum_heart_rate": "thalach",
    "exerciseangina": "exang",
    "exercise_angina": "exang",
    "st_slope": "slope",
    "number_of_major_vessels": "ca",
    "num_major_vessels": "ca",
    "heart_disease": "target",
    "heartdisease": "target",
    "num": "target",
}

FEATURE_LABELS: Final = {
    "age": "Age in years",
    "sex": "Sex (0 = female, 1 = male)",
    "cp": "Chest pain type code",
    "trestbps": "Resting blood pressure (mm Hg)",
    "chol": "Serum cholesterol (mg/dL)",
    "fbs": "Fasting blood sugar > 120 mg/dL (0 = no, 1 = yes)",
    "restecg": "Resting ECG code",
    "thalach": "Maximum heart rate achieved (bpm)",
    "exang": "Exercise-induced angina (0 = no, 1 = yes)",
    "oldpeak": "ST depression induced by exercise relative to rest",
    "slope": "Peak exercise ST slope code",
    "ca": "Number of major vessels (0-4)",
    "thal": "Thalassemia code (use the coding in your dataset)",
}


def normalize_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Normalize common CSV column names to the project's canonical schema."""
    normalized = frame.copy()
    columns = []
    for column in normalized.columns:
        name = re.sub(r"[^a-z0-9]+", "_", str(column).strip().lower()).strip("_")
        columns.append(ALIASES.get(name, name))
    normalized.columns = columns
    if normalized.columns.duplicated().any():
        duplicates = normalized.columns[normalized.columns.duplicated()].tolist()
        raise ValueError(f"CSV has duplicate columns after normalization: {duplicates}")
    return normalized


def load_training_data(csv_path: Path) -> tuple[pd.DataFrame, pd.Series]:
    """Load and validate canonical heart-disease features and binary target."""
    if not csv_path.is_file():
        raise FileNotFoundError(f"Dataset not found: {csv_path}")

    frame = normalize_columns(pd.read_csv(csv_path, na_values=["?"]))
    missing = [column for column in (*REQUIRED_FEATURES, "target") if column not in frame.columns]
    if missing:
        raise ValueError(
            "CSV is missing required columns: "
            + ", ".join(missing)
            + f". Required columns: {', '.join((*REQUIRED_FEATURES, 'target'))}"
        )

    feature_columns = [feature for feature in FEATURES if feature in frame.columns]
    frame = frame.loc[:, [*feature_columns, "target"]].copy()
    for column in (*feature_columns, "target"):
        original = frame[column]
        converted = pd.to_numeric(original, errors="coerce")
        malformed = original.notna() & converted.isna()
        if malformed.any():
            raise ValueError(f"Column '{column}' contains non-numeric values.")
        if converted.isin([float("inf"), float("-inf")]).any():
            raise ValueError(f"Column '{column}' contains an infinite value.")
        frame[column] = converted

    for column in CATEGORICAL_FEATURES:
        if column not in feature_columns:
            continue
        values = frame[column].dropna()
        if (values % 1 != 0).any():
            raise ValueError(f"Column '{column}' must contain whole-number category codes.")

    if frame["target"].isna().any():
        raise ValueError("The target column contains missing values.")
    all_missing_required = [
        column for column in REQUIRED_FEATURES if frame[column].isna().all()
    ]
    if all_missing_required:
        raise ValueError(
            "These required feature columns contain no usable values: "
            + ", ".join(all_missing_required)
            + "."
        )
    feature_columns = [
        column
        for column in feature_columns
        if column not in OPTIONAL_FEATURES or not frame[column].isna().all()
    ]
    if not frame["target"].isin([0, 1, 2, 3, 4]).all():
        raise ValueError("Target values must be 0/1 or disease severity values from 0 to 4.")

    labels = (frame.pop("target") > 0).astype("int64")
    if labels.nunique() != 2:
        raise ValueError("Training data must contain both target classes: 0 (no disease) and >0 (disease).")
    if len(labels) < 6 or labels.value_counts().min() < 2:
        raise ValueError("At least six records, including two examples of each target class, are required.")
    return frame.loc[:, feature_columns], labels


def build_model(features: Sequence[str]) -> Pipeline:
    """Build a preprocessing and logistic-regression classification pipeline."""
    numeric_features = [feature for feature in features if feature in NUMERIC_FEATURES]
    categorical_features = [
        feature for feature in features if feature in CATEGORICAL_FEATURES
    ]
    preprocessing = ColumnTransformer(
        transformers=[
            (
                "numeric",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric_features,
            ),
            (
                "categorical",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                categorical_features,
            ),
        ]
    )
    return Pipeline(
        steps=[
            ("preprocessing", preprocessing),
            ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced")),
        ]
    )


def evaluate_and_train(features: pd.DataFrame, labels: pd.Series) -> tuple[Pipeline, float, float]:
    """Evaluate on a held-out split, then fit the final model on all available data."""
    train_features, test_features, train_labels, test_labels = train_test_split(
        features,
        labels,
        test_size=0.2,
        random_state=42,
        stratify=labels,
    )
    feature_names = list(features.columns)
    evaluation_model = build_model(feature_names)
    evaluation_model.fit(train_features, train_labels)
    test_predictions = evaluation_model.predict(test_features)
    accuracy = accuracy_score(test_labels, test_predictions)
    balanced_accuracy = balanced_accuracy_score(test_labels, test_predictions)

    final_model = build_model(feature_names)
    final_model.fit(features, labels)
    return final_model, float(accuracy), float(balanced_accuracy)


def predict_patient(model: Pipeline, patient: dict[str, float]) -> tuple[int, float]:
    """Return the predicted binary class and estimated positive-class probability."""
    feature_names = list(model.feature_names_in_)
    patient_frame = pd.DataFrame([{feature: patient[feature] for feature in feature_names}])
    prediction = int(model.predict(patient_frame)[0])
    probability = float(model.predict_proba(patient_frame)[0][1])
    return prediction, probability


def prompt_for_patient(training_features: pd.DataFrame) -> dict[str, float]:
    """Collect and validate feature values from the terminal."""
    patient: dict[str, float] = {}
    category_values = {
        feature: sorted(training_features[feature].dropna().unique().tolist())
        for feature in CATEGORICAL_FEATURES
        if feature in training_features.columns
    }
    print("\nEnter the patient's measurements using the same category codes as your CSV.")
    print("Press Ctrl+C to cancel.\n")
    for feature in training_features.columns:
        label = FEATURE_LABELS[feature]
        if feature in CATEGORICAL_FEATURES:
            codes = ", ".join(str(int(code)) for code in category_values[feature])
            label = f"{label} [codes in dataset: {codes}]"
        while True:
            raw_value = input(f"{label}: ").strip()
            try:
                value = float(raw_value)
            except ValueError:
                print("Please enter a numeric value.")
                continue
            if not math.isfinite(value):
                print("Please enter a finite number.")
                continue
            if feature in CATEGORICAL_FEATURES and value != int(value):
                print("Category codes must be whole numbers.")
                continue
            if feature in CATEGORICAL_FEATURES and value not in category_values[feature]:
                codes = ", ".join(str(int(code)) for code in category_values[feature])
                print(f"Use a category code present in the training data: {codes}.")
                continue
            if feature == "age" and not 1 <= value <= 120:
                print("Age must be between 1 and 120.")
                continue
            if feature == "ca" and not 0 <= value <= 4:
                print("The major-vessel count must be between 0 and 4.")
                continue
            if feature == "thal" and not 0 <= value <= 7:
                print("The thalassemia code must be between 0 and 7.")
                continue
            patient[feature] = value
            break
    return patient


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Train a heart-disease model from a labeled CSV and predict a patient's risk class."
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=Path(__file__).with_name("heart.csv"),
        help="Path to a labeled CSV (default: heart.csv beside this script).",
    )
    args = parser.parse_args()

    try:
        features, labels = load_training_data(args.data)
        model, accuracy, balanced_accuracy = evaluate_and_train(features, labels)
    except (FileNotFoundError, pd.errors.ParserError, UnicodeDecodeError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1

    print(f"Loaded {len(features)} patient records from {args.data}.")
    print(f"Held-out accuracy: {accuracy:.1%}")
    print(f"Held-out balanced accuracy: {balanced_accuracy:.1%}")
    print("\nThis is an educational prediction, not a medical diagnosis.")

    try:
        patient = prompt_for_patient(features)
    except (EOFError, KeyboardInterrupt):
        print("\nPrediction cancelled.")
        return 0

    prediction, probability = predict_patient(model, patient)
    result = "Higher likelihood of heart disease" if prediction else "Lower likelihood of heart disease"
    print(f"\nPrediction: {result}")
    print(f"Model-estimated probability for the disease class: {probability:.1%}")
    print("This result is not a diagnosis. Consult a qualified healthcare professional.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())