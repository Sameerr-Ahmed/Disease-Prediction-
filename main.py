
import argparse
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from dataset       import load_all, LOADERS
from model         import train_and_evaluate_all, get_best_model
from train         import run as run_training


def parse_args():
    parser = argparse.ArgumentParser(
        description="Disease Prediction — full ML pipeline"
    )
    parser.add_argument(
        "--no-plots", action="store_true",
        help="Skip plot generation (faster, no matplotlib needed)"
    )
    parser.add_argument(
        "--dataset", choices=list(LOADERS.keys()), default=None,
        help="Run on a single dataset instead of all three"
    )
    return parser.parse_args()

def print_final_summary(all_results: dict, datasets: dict):
    print("\n" + "=" * 65)
    print("  FINAL SUMMARY — Best Model Per Dataset")
    print("=" * 65)
    for dk, results in all_results.items():
        ds_name   = datasets[dk]["name"]
        best_name, best = get_best_model(results)
        print(f"\n  {ds_name}")
        print(f"    Best Model : {best_name}")
        print(f"    Accuracy   : {best['accuracy']:.4f}")
        print(f"    F1 Score   : {best['f1']:.4f}")
        print(f"    ROC-AUC    : {best['roc_auc']:.4f}")
        print(f"    Confusion Matrix:\n      {best['confusion_matrix']}")
    print("\n" + "=" * 65 + "\n")


def main():
    args = parse_args()

    print("\n" + "=" * 65)
    print("   Disease Prediction from Medical Data")
    print("   Datasets : Heart Disease | Diabetes | Breast Cancer")
    print("   Models   : Logistic Regression | SVM | Random Forest | XGBoost")
    print("=" * 65 + "\n")

    print("[Step 1] Loading datasets ...")
    if args.dataset:
        from dataset import LOADERS
        try:
            single = LOADERS[args.dataset]()
            datasets = {args.dataset: single}
        except FileNotFoundError as e:
            print(f"ERROR: {e}")
            sys.exit(1)
    else:
        datasets = load_all()

    if not datasets:
        print("ERROR: No datasets could be loaded. "
              "Check that your Datasets/ folder contains the CSV files.")
        sys.exit(1)

    print(f"  Loaded {len(datasets)} dataset(s): "
          f"{', '.join(d['name'] for d in datasets.values())}\n")

    print("[Step 2] Training and evaluating models ...")
    all_results = {}
    for dk, dataset in datasets.items():
        print(f"\n  ── {dataset['name']} ──")
        all_results[dk] = train_and_evaluate_all(dataset)

    print("\n[Step 3] Saving models and results ...")
    import pickle, csv, numpy as np
    BASE_DIR         = os.path.dirname(os.path.abspath(__file__))
    SAVED_MODELS_DIR = os.path.join(BASE_DIR, "saved_models")
    RESULTS_DIR      = os.path.join(BASE_DIR, "results")
    RESULTS_CSV      = os.path.join(RESULTS_DIR, "results_summary.csv")

    os.makedirs(SAVED_MODELS_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR,      exist_ok=True)

    if os.path.exists(RESULTS_CSV):
        os.remove(RESULTS_CSV)

    csv_rows = []
    for dk, results in all_results.items():
        ds_name = datasets[dk]["name"]
        for mname, m in results.items():
            safe  = mname.lower().replace(" ", "_")
            fname = f"{dk}__{safe}.pkl"
            with open(os.path.join(SAVED_MODELS_DIR, fname), "wb") as f:
                pickle.dump(m["model"], f)
            csv_rows.append({
                "dataset":   ds_name,
                "model":     mname,
                "accuracy":  round(m["accuracy"],  4),
                "precision": round(m["precision"], 4),
                "recall":    round(m["recall"],    4),
                "f1":        round(m["f1"],        4),
                "roc_auc":   round(m["roc_auc"],   4)
                             if not np.isnan(m["roc_auc"]) else "N/A",
            })

    with open(RESULTS_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)

    print(f"  ✔ Models  → saved_models/  ({len(csv_rows)} files)")
    print(f"  ✔ Results → results/results_summary.csv")
    #final
    print_final_summary(all_results, datasets)

    print("  Run 'python visualization.py' any time to regenerate plots.")
    print("  Trained models are in  saved_models/  (loadable with pickle)\n")


if __name__ == "__main__":
    main()