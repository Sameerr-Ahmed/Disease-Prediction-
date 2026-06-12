import numpy as np
from sklearn.linear_model    import LogisticRegression
from sklearn.svm             import SVC
from sklearn.ensemble        import RandomForestClassifier
from sklearn.metrics         import (accuracy_score, precision_score,
                                     recall_score, f1_score,
                                     roc_auc_score, confusion_matrix,
                                     classification_report)
from xgboost import XGBClassifier


# model register 

def get_models() -> dict:
    """
    Returns a dict of {model_name: unfitted_estimator}.
    All models use fixed random_state=42 for reproducibility.
    """
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            random_state=42,
            solver="lbfgs",
            C=1.0,
        ),
        "SVM": SVC(
            kernel="rbf",
            C=1.0,
            gamma="scale",
            probability=True,   # needed for ROC-AUC
            random_state=42,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=None,
            min_samples_split=2,
            random_state=42,
            n_jobs=-1,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=200,
            learning_rate=0.1,
            max_depth=6,
            use_label_encoder=False,
            eval_metric="logloss",
            random_state=42,
            verbosity=0,
        ),
    }


# training & evaluation 

def train_model(model, X_train, y_train):
    """Fit a single model and return it."""
    model.fit(X_train, y_train)
    return model


def evaluate_model(model, X_test, y_test) -> dict:
    """
    Evaluate a fitted model and return a metrics dict:
      accuracy, precision, recall, f1, roc_auc, confusion_matrix
    """
    y_pred  = model.predict(X_test)

    # ROC-AUC: use predict_proba if available, else decision_function
    try:
        y_prob = model.predict_proba(X_test)[:, 1]
        roc    = roc_auc_score(y_test, y_prob)
    except Exception:
        roc = float("nan")

    metrics = {
        "accuracy":         accuracy_score(y_test, y_pred),
        "precision":        precision_score(y_test, y_pred, zero_division=0),
        "recall":           recall_score(y_test, y_pred, zero_division=0),
        "f1":               f1_score(y_test, y_pred, zero_division=0),
        "roc_auc":          roc,
        "confusion_matrix": confusion_matrix(y_test, y_pred),
        "y_pred":           y_pred,
        "y_prob":           y_prob if not isinstance(roc, float) or not np.isnan(roc) else None,
        "report":           classification_report(y_test, y_pred, zero_division=0),
    }
    return metrics


def train_and_evaluate_all(dataset: dict) -> dict:
    """
    Given a dataset dict (from dataset.py), train + evaluate every model.
    Returns a dict keyed by model name, each value a metrics dict.
    """
    X_train = dataset["X_train"]
    X_test  = dataset["X_test"]
    y_train = dataset["y_train"]
    y_test  = dataset["y_test"]

    results = {}
    models  = get_models()

    for model_name, model in models.items():
        print(f"    ▸ Training {model_name} ...", end=" ", flush=True)
        fitted  = train_model(model, X_train, y_train)
        metrics = evaluate_model(fitted, X_test, y_test)
        results[model_name] = {**metrics, "model": fitted}
        print(f"Done  (Acc: {metrics['accuracy']:.4f}  "
              f"F1: {metrics['f1']:.4f}  "
              f"AUC: {metrics['roc_auc']:.4f})")

    return results


def get_best_model(results: dict) -> tuple:
    """Return (model_name, metrics) of the model with the highest F1 score."""
    best_name = max(results, key=lambda k: results[k]["f1"])
    return best_name, results[best_name]

# quick test 
if __name__ == "__main__":
    print("Available models:")
    for name in get_models():
        print(f"  - {name}")