import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

# paths 
BASE_DIR     = os.path.dirname(os.path.abspath(__file__))
DATASETS_DIR = os.path.join(BASE_DIR, "Datasets")

DATASET_FILES = {
    "heart":         "heart.csv",
    "diabetes":      "diabetes.csv",
    "breast_cancer": "breast-cancer-wisconsin-data_data.csv",
}

# helpers 

def _load_csv(name: str) -> pd.DataFrame:
    path = os.path.join(DATASETS_DIR, DATASET_FILES[name])
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"[dataset] '{DATASET_FILES[name]}' not found in {DATASETS_DIR}"
        )
    df = pd.read_csv(path)
    print(f"[dataset] Loaded '{name}' → {df.shape[0]} rows, {df.shape[1]} cols")
    return df


def _split_and_scale(X, y, test_size=0.2, random_state=42):
    """Train/test split + StandardScaler (fit on train only)."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test  = scaler.transform(X_test)
    return X_train, X_test, y_train, y_test, scaler


#individual loaders 

def load_heart() -> dict:
    """
    Target : 'target'  (1 = disease, 0 = no disease)
    Drop   : nothing — all 13 features are used.
    """
    df = _load_csv("heart")

    # Some Kaggle versions have extra unnamed columns
    df = df.loc[:, ~df.columns.str.contains(r'^Unnamed')]

    # Ensure target column exists.If not throw error 
    if "target" not in df.columns:
        raise ValueError("[dataset] 'heart.csv' has no 'target' column. "
                         "Check your file — expected Kaggle UCI Heart Disease.")

    X = df.drop(columns=["target"])
    y = df["target"]

    zero_invalid = ["trestbps", "chol", "thalach"]
    for col in zero_invalid:
        if col in X.columns:
            X[col] = X[col].replace(0, np.nan)

    imputer = SimpleImputer(strategy="median")
    X = pd.DataFrame(imputer.fit_transform(X), columns=X.columns)

    X_train, X_test, y_train, y_test, scaler = _split_and_scale(X.values, y.values)

    return {
        "name":        "Heart Disease",
        "X_train":     X_train,
        "X_test":      X_test,
        "y_train":     y_train,
        "y_test":      y_test,
        "scaler":      scaler,
        "feature_names": list(X.columns),
        "class_names": ["No Disease", "Disease"],
    }


def load_diabetes() -> dict:
    """
    Target : 'Outcome'  (1 = diabetic, 0 = not)
    Zeros in certain columns are medically invalid → replace with median.
    """
    df = _load_csv("diabetes")

    if "Outcome" not in df.columns:
        raise ValueError("[dataset] 'diabetes.csv' has no 'Outcome' column.")

    X = df.drop(columns=["Outcome"])
    y = df["Outcome"]

    # Columns where 0 is impossible
    zero_invalid = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
    for col in zero_invalid:
        if col in X.columns:
            X[col] = X[col].replace(0, np.nan)

    imputer = SimpleImputer(strategy="median")
    X = pd.DataFrame(imputer.fit_transform(X), columns=X.columns)

    X_train, X_test, y_train, y_test, scaler = _split_and_scale(X.values, y.values)

    return {
        "name":        "Diabetes",
        "X_train":     X_train,
        "X_test":      X_test,
        "y_train":     y_train,
        "y_test":      y_test,
        "scaler":      scaler,
        "feature_names": list(X.columns),
        "class_names": ["Non-Diabetic", "Diabetic"],
    }


def load_breast_cancer() -> dict:
    """
    Target : 'diagnosis'  (M = Malignant → 1, B = Benign → 0)
    Drop   : 'id' (identifier) and any unnamed columns.
    """
    df = _load_csv("breast_cancer")

    # Drop id and unnamed columns
    drop_cols = [c for c in df.columns if c == "id" or c.startswith("Unnamed")]
    df = df.drop(columns=drop_cols)

    if "diagnosis" not in df.columns:
        raise ValueError("[dataset] Breast cancer CSV has no 'diagnosis' column.")

    df["diagnosis"] = df["diagnosis"].map({"M": 1, "B": 0})
    df = df.dropna(subset=["diagnosis"])

    X = df.drop(columns=["diagnosis"])
    y = df["diagnosis"].astype(int)

    imputer = SimpleImputer(strategy="median")
    X = pd.DataFrame(imputer.fit_transform(X), columns=X.columns)

    X_train, X_test, y_train, y_test, scaler = _split_and_scale(X.values, y.values)

    return {
        "name":        "Breast Cancer",
        "X_train":     X_train,
        "X_test":      X_test,
        "y_train":     y_train,
        "y_test":      y_test,
        "scaler":      scaler,
        "feature_names": list(X.columns),
        "class_names": ["Benign", "Malignant"],
    }


# public API

LOADERS = {
    "heart":         load_heart,
    "diabetes":      load_diabetes,
    "breast_cancer": load_breast_cancer,
}


def load_all() -> dict:
    """Load and return all 3 datasets as a dict keyed by name."""
    results = {}
    for key, fn in LOADERS.items():
        try:
            results[key] = fn()
        except FileNotFoundError as e:
            print(f"[dataset] WARNING: {e}")
    return results

if __name__ == "__main__":
    datasets = load_all()
    for key, data in datasets.items():
        print(f"\n  {data['name']}")
        print(f"    Train: {data['X_train'].shape}  Test: {data['X_test'].shape}")
        print(f"    Classes: {data['class_names']}")
        print(f"    Features ({len(data['feature_names'])}): "
              f"{data['feature_names'][:5]} ...")