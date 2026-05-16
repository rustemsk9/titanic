"""
Persist results to JSON, NPZ, and PKL.
"""

import json
import numpy as np
import joblib
from datetime import datetime
from config import RESULTS_DIR, TEST_CSV


def write_submission_csv(predictions, output_dir=RESULTS_DIR):
    """Write Kaggle-style Titanic submission CSV: PassengerId, Survived."""
    import pandas as pd

    output_dir.mkdir(parents=True, exist_ok=True)
    test_df = pd.read_csv(TEST_CSV, na_values=["?", ""])

    if "PassengerId" in test_df.columns:
        submission = pd.DataFrame(
            {
                "PassengerId": test_df["PassengerId"].astype(int).to_numpy(),
                "Survived": np.asarray(predictions).astype(int),
            }
        )
    else:
        submission = pd.DataFrame(
            {
                "PassengerId": np.arange(1, len(predictions) + 1, dtype=int),
                "Survived": np.asarray(predictions).astype(int),
            }
        )

    submission_path = output_dir / "submission.csv"
    submission.to_csv(submission_path, index=False)
    print(f"Submission saved to {submission_path}")
    return submission_path


def save(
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
    final_preds_labeled=None,
    final_proba=None,
    final_conf=None,
):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # ── JSON ──
    models_json = {}
    for name, res in all_results.items():
        models_json[name] = {
            "best_cv_score": float(res["best_cv_score"]),
            "train_accuracy": float(res["train_accuracy"]),
            "test_accuracy": float(res["test_accuracy"]),
            "overfit_gap": float(res["overfit_gap"]),
            "training_time_s": round(float(res.get("training_time_s", 0)), 2),
            "best_params": {
                k: v if isinstance(v, (int, float, bool, str)) else str(v)
                for k, v in res["best_params"].items()
            },
            "needs_scaling": name in ("KNN", "SVM", "LogisticRegression"),
        }

    if (
        final_preds_labeled is not None
        and final_proba is not None
        and final_conf is not None
    ):
        test_csv_predictions = {
            # "predictions_labeled": final_preds_labeled.tolist(),
            "confidence_stats": {
                "mean": float(final_conf),
                "min": float(final_proba.max(axis=1).min()),
                "max": float(final_proba.max(axis=1).max()),
                "std": float(final_proba.max(axis=1).std()),
            },
            "num_samples": len(final_preds_labeled),
        }
    else:
        test_csv_predictions = {
            "status": "skipped",
            "reason": "External test.csv prediction unavailable; core artifacts were still saved.",
            "num_samples": 0,
        }

    results = {
        "timestamp": datetime.now().isoformat(),
        "best_model": best_name,
        "best_test_accuracy": float(best_score),
        "models": models_json,
        "best_params": {
            k: v if isinstance(v, (int, float, bool, str)) else str(v)
            for k, v in clf.best_params_.items()
        },
        "test_accuracy": float(best_score),
        "confusion_matrix": cm.tolist(),
        "class_labels": [int(l) for l in labels],
        "learning_curve": {
            "train_sizes": train_sizes.tolist(),
            "train_scores_mean": train_scores.mean(axis=1).tolist(),
            "train_scores_std": train_scores.std(axis=1).tolist(),
            "val_scores_mean": val_scores.mean(axis=1).tolist(),
            "val_scores_std": val_scores.std(axis=1).tolist(),
        },
        "test_probabilities": {
            "shape": list(y_proba.shape),
            "mean_per_class": y_proba.mean(axis=0).tolist(),
        },
        "feature_selection": {
            "variance_threshold": feature_selection_results["variance_threshold"],
            "mutual_information": {
                k: float(v)
                for k, v in feature_selection_results["mutual_information"].items()
            },
            "chi2_scores": {
                k: float(v) for k, v in feature_selection_results["chi2_scores"].items()
            },
        },
        "final_feature_count": len(surviving_cols),
        "final_features": list(surviving_cols),
        "test_csv_predictions": test_csv_predictions,
    }

    json_path = RESULTS_DIR / "analysis_results.json"
    with open(json_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {json_path}")

    # ── NPZ ──
    npz_path = RESULTS_DIR / "analysis_arrays.npz"
    np.savez(
        npz_path,
        y_test=np.array(y_test),
        y_pred=np.array(y_pred),
        y_proba=y_proba,
        confusion_matrix=cm,
        train_sizes=train_sizes,
        train_scores=train_scores,
        val_scores=val_scores,
        final_predictions_labeled=(
            np.asarray(final_preds_labeled)
            if final_preds_labeled is not None
            else np.array([], dtype=int)
        ),
        final_predictions_proba=(
            np.asarray(final_proba)
            if final_proba is not None
            else np.array([], dtype=float)
        ),
    )
    print(f"Arrays saved to {npz_path}")

    # ── PKL (best pipeline) ──
    pkl_path = RESULTS_DIR / "best_model.pkl"
    joblib.dump(clf, pkl_path)
    print(f"Best model ({best_name}) saved to {pkl_path}")

    # ── test_predictions.csv ──
    import pandas as pd

    if final_preds_labeled is not None and final_proba is not None:
        csv_path = RESULTS_DIR / "test_predictions.csv"
        pd.DataFrame(
            {
                "Survived": final_preds_labeled,
                "confidence": final_proba.max(axis=1),
            }
        ).to_csv(csv_path, index_label="Id")
        print(f"Test predictions saved to {csv_path}")

        # ── Kaggle submission.csv ──
        write_submission_csv(final_preds_labeled, RESULTS_DIR)
    else:
        print(
            "[warn] test_predictions.csv and submission.csv were skipped (no test predictions)."
        )
