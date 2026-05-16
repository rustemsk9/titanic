#!/usr/bin/env python3
"""
Main entry-point — two modes:

  python scripts/main.py
      Full pipeline: train → evaluate → predict → save results + pkl

  python scripts/main.py --predict [--model path/to/best_model.pkl]
      Skip training. Load saved pkl, run predict on test.csv, print confidence stats.
      Defaults to results/best_model.pkl if --model is not specified.
"""

import argparse
import joblib

from config import RANDOM_STATE, TEST_SIZE, RESULTS_DIR
from predict import predict_test_csv


def run_full_pipeline():
    import time
    from sklearn.model_selection import train_test_split
    from preprocessing_feature_engineering import load_train_data, prepare_titanic_split
    from model_selection import (
        get_models,
        run_grid_search,
        print_summary,
        evaluate_best,
    )
    from save_results import save

    t_total = time.perf_counter()

    # 1. Load raw Titanic data
    X, y = load_train_data()

    # 2. Split raw data so vocab/ticket stats are learned only from train split
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        stratify=y,
        random_state=RANDOM_STATE,
    )
    print(f"\nRaw Train: {X_train_raw.shape}, Raw Test: {X_test_raw.shape}")

    # 3. Titanic preprocessing and category encoding for split train/test
    X_train, X_test, preprocess_state = prepare_titanic_split(
        X_train_raw,
        X_test_raw,
        feature_set="legacy-core",
    )
    scale_pos_weight = float((y_train == 0).sum()) / float((y_train == 1).sum())
    print(f"Processed Train: {X_train.shape}, Processed Test: {X_test.shape}")

    # 4. Model selection - make_pipeline now delegates to build_pipeline
    models = get_models(
        preprocess_state["cat_cols"],
        preprocess_state["cat_dims"],
        preprocess_state["num_cols"],
        scale_pos_weight,
    )
    all_results, best_name, best_score = run_grid_search(
        models,
        X_train,
        X_test,
        y_train,
        y_test,
    )
    print_summary(all_results, best_name, best_score)

    # 5. Evaluate best
    clf, cm, labels, y_pred, y_proba, train_sizes, train_scores, val_scores = (
        evaluate_best(all_results, best_name, X_train, X_test, y_train, y_test)
    )

    # 6. Feature selection is disabled for Titanic, but save output keeps schema.
    best_pipe = all_results[best_name]["grid"].best_estimator_
    sel_step = best_pipe.named_steps.get("sel")
    if sel_step is not None:
        feature_selection_results = sel_step.get_feature_selection_results()
        surviving_cols = sel_step.cols_to_keep_
    else:
        feature_selection_results = {
            "variance_threshold": {"threshold": None, "dropped_cols": []},
            "mutual_information": {},
            "chi2_scores": {},
        }
        surviving_cols = list(X_train.columns)

    # 7. Predict Titanic test.csv with the split-learned preprocessing state.
    # If external test data is unavailable, continue and save core artifacts.
    final_preds = final_proba = final_conf = None
    try:
        final_preds, final_proba, final_conf = predict_test_csv(clf, preprocess_state)
    except FileNotFoundError as exc:
        print(f"[warn] Skipping external test prediction: {exc}")
    except Exception as exc:
        print(f"[warn] External test prediction failed: {type(exc).__name__}: {exc}")

    # 8. Save JSON + NPZ + PKL
    save(
        all_results,
        best_name,
        best_score,
        clf,
        cm,
        labels,
        y_test,
        y_pred,
        y_proba,
        train_sizes,
        train_scores,
        val_scores,
        feature_selection_results,
        surviving_cols,
        final_preds,
        final_proba,
        final_conf,
    )

    # Timing summary
    total_elapsed = time.perf_counter() - t_total
    print(f"\n{'=' * 50}")
    print("  TIMING SUMMARY")
    print(f"{'=' * 50}")
    for name, res in all_results.items():
        t = res.get("training_time_s", 0)
        print(f"  {name:<30} {t:>8.1f}s")
    print(f"  {'─' * 40}")
    print(f"  {'Total pipeline':<30} {total_elapsed:>8.1f}s")
    print(f"{'=' * 50}")


def run_predict_only(model_path):
    import pandas as pd
    from pathlib import Path
    from config import TEST_CSV
    from preprocessing_feature_engineering import load_train_data, prepare_titanic_split
    from save_results import write_submission_csv

    model_path = Path(model_path)
    if not model_path.exists():
        print(f"❌ Model file not found: {model_path}")
        print("   Run without --predict first to train and save a model.")
        return
    print(f"Loading model from {model_path} ...")
    clf = joblib.load(model_path)
    print("Model loaded.")

    # Rebuild preprocessing state from full Titanic train and current test files.
    X_raw, _ = load_train_data()
    try:
        test_raw = pd.read_csv(TEST_CSV, na_values=["?", ""])
    except FileNotFoundError:
        print(f"❌ Test CSV not found: {TEST_CSV}")
        print("   Set TITANIC_TEST_CSV env var or place file in data/also/test.csv")
        return
    _, _, preprocess_state = prepare_titanic_split(
        X_raw,
        test_raw,
        feature_set="legacy-core",
    )

    final_preds, final_proba, final_conf = predict_test_csv(clf, preprocess_state)
    print(f"\nPredictions (first 20): {final_preds[:20].tolist()}")
    print(f"Total samples predicted: {len(final_preds)}")
    print(f"Confidence mean: {final_conf:.4f}")
    print(f"Confidence min:  {final_proba.max(axis=1).min():.4f}")
    print(f"Confidence max:  {final_proba.max(axis=1).max():.4f}")

    csv_path = RESULTS_DIR / "test_predictions.csv"
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "Survived": final_preds,
            "confidence": final_proba.max(axis=1),
        }
    ).to_csv(csv_path, index_label="Id")
    print(f"Test predictions saved to {csv_path}")

    submission_path = write_submission_csv(final_preds, RESULTS_DIR)
    print(f"Submission written to {submission_path}")


def main():
    parser = argparse.ArgumentParser(description="Titanic Survival Prediction")
    parser.add_argument(
        "--predict",
        action="store_true",
        help="Skip training, load saved .pkl and predict on test.csv",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Path to .pkl model file (default: results/best_model.pkl)",
    )
    args = parser.parse_args()

    if args.predict:
        model_path = args.model or str(RESULTS_DIR / "best_model.pkl")
        run_predict_only(model_path)
    else:
        run_full_pipeline()


if __name__ == "__main__":
    main()
