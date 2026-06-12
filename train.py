import os
import pickle
import csv
import time
import numpy as np
import joblib
from dataset import load_all
from model   import train_and_evaluate_all, get_best_model

#output 
BASE_DIR         = os.path.dirname(os.path.abspath(__file__))
SAVED_MODELS_DIR = os.path.join(BASE_DIR, "saved_models")
RESULTS_DIR      = os.path.join(BASE_DIR, "results")

os.makedirs(SAVED_MODELS_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR,      exist_ok=True)

RESULTS_CSV = os.path.join(RESULTS_DIR, "results_summary.csv")

# helpers

def _print_table(dataset_name: str, results: dict):
    """Pretty-print a results table for one dataset."""
    header = f"\n{'─'*65}\n  {dataset_name}\n{'─'*65}"
    print(header)
    print(f"  {'Model':<22} {'Accuracy':>9} {'Precision':>10} "
          f"{'Recall':>8} {'F1':>8} {'ROC-AUC':>9}")
    print(f"  {'─'*22} {'─'*9} {'─'*10} {'─'*8} {'─'*8} {'─'*9}")
    for name, m in results.items():
        auc = f"{m['roc_auc']:.4f}" if not np.isnan(m['roc_auc']) else "  N/A  "
        print(f"  {name:<22} {m['accuracy']:>9.4f} {m['precision']:>10.4f} "
              f"{m['recall']:>8.4f} {m['f1']:>8.4f} {auc:>9}")
    best_name, best = get_best_model(results)
    print(f"\n  ★ Best model (F1): {best_name}  →  F1 = {best['f1']:.4f}")


def _save_model(model, dataset_key: str, model_name: str):
    """Pickle a fitted model to saved_models/."""
    safe_model = model_name.lower().replace(" ", "_")
    filename   = f"{dataset_key}__{safe_model}.pkl"
    path       = os.path.join(SAVED_MODELS_DIR, filename)
    with open(path, "wb") as f:
        pickle.dump(model, f)
    return path


def _append_csv(rows: list):
    """Append result rows to the summary CSV."""
    file_exists = os.path.exists(RESULTS_CSV)
    with open(RESULTS_CSV, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "dataset", "model", "accuracy", "precision",
            "recall", "f1", "roc_auc"
        ])
        if not file_exists:
            writer.writeheader()
        writer.writerows(rows)


# main pipeline 

def run():
    print("=" * 65)
    print("   Disease Prediction from Medical Data — Training Pipeline")
    print("=" * 65)

    t0 = time.time()

    # 1. Load datasets
    print("\n[1/3] Loading datasets ...")
    datasets = load_all()

    if not datasets:
        print("[train] No datasets loaded. Check your Datasets/ folder.")
        return

    # 2. Train & evaluate
    print("\n[2/3] Training models ...")
    all_results = {}
    csv_rows    = []

    for ds_key, dataset in datasets.items():
        print(f"\n  Dataset: {dataset['name']}")
        results = train_and_evaluate_all(dataset)
        all_results[ds_key] = results

        # Save models + collect CSV rows
        for model_name, m in results.items():
            path = _save_model(m["model"], ds_key, model_name)
            csv_rows.append({
                "dataset":   dataset["name"],
                "model":     model_name,
                "accuracy":  round(m["accuracy"],  4),
                "precision": round(m["precision"], 4),
                "recall":    round(m["recall"],    4),
                "f1":        round(m["f1"],        4),
                "roc_auc":   round(m["roc_auc"],   4) if not np.isnan(m["roc_auc"]) else "N/A",
            })
            print(f"     Saved model → {os.path.relpath(path, BASE_DIR)}")

        # Save scaler for this dataset
        scaler_path = os.path.join(SAVED_MODELS_DIR, f"{ds_key}_scaler.pkl")
        joblib.dump(dataset["scaler"], scaler_path)
        print(f"     Saved scaler → {os.path.relpath(scaler_path, BASE_DIR)}")

        _print_table(dataset["name"], results)

    # 3. Save summary CSV
    print(f"\n[3/3] Saving summary → {os.path.relpath(RESULTS_CSV, BASE_DIR)}")
    # Overwrite cleanly
    if os.path.exists(RESULTS_CSV):
        os.remove(RESULTS_CSV)
    _append_csv(csv_rows)

    elapsed = time.time() - t0
    print(f"\n{'='*65}")
    print(f"   Training complete in {elapsed:.1f}s")
    print(f"  Models saved in : saved_models/")
    print(f"  Scalers saved in: saved_models/")
    print(f"  Results saved in: results/results_summary.csv")
    print(f"  Run  python visualization.py  to generate plots.")
    print(f"{'='*65}\n")

    return all_results


# entry point 
if __name__ == "__main__":
    run()