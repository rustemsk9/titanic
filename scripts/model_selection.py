"""
Model definitions and grid-search training loop.
"""

import gc
import os
import time
import traceback
import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV, StratifiedShuffleSplit, learning_curve
from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from xgboost import XGBRFClassifier, XGBClassifier

from config import RANDOM_STATE, CV_STRATEGY
from preprocessing_feature_engineering import build_pipeline, resolve_runtime_devices

XGB_N_JOBS = max(1, (os.cpu_count() or 2) - 1)  #
GRIDSEARCH_SCORING = "f1"
LEARNING_CURVE_SCORING = "f1"


# ── Model definitions ────────────────────────────────────────
def get_models(cat_cols, cat_dims, num_cols, scale_pos_weight):
    """
    Return dict of {name: {"pipe": Pipeline, "params": dict}}.

        Every pipeline is built from Titanic's build_pipeline():
            features - numeric impute/scale + neural categorical embeddings
            clf      - classifier being tuned
    """

    def make_pipeline(clf):
        return build_pipeline(
            cat_cols=cat_cols,
            cat_dims=cat_dims,
            num_cols=num_cols,
            scale_pos_weight=scale_pos_weight,
            classifier=clf,
        )

    models = {
        "XGBRF": {
            "pipe": make_pipeline(
                XGBRFClassifier(
                    random_state=RANDOM_STATE,
                    # tree_method="hist",
                    n_estimators=100,
                    n_jobs=XGB_N_JOBS,
                    device=(
                        "mps"
                        if resolve_runtime_devices()["xgb_device"] == "mps"
                        else "cpu"
                    ),
                    eval_metric="logloss",
                )
            ),
            #     "params": {
            #         "features__cat__neural_vec__embedding_dims": [2, 3, 5],
            #         "features__cat__neural_vec__lr": [0.01, 0.005],
            #         "features__cat__neural_vec__epochs": [50, 100],
            #         "clf__n_estimators": [100],
            #         "clf__max_depth": [3, 5],
            #         "clf__min_child_weight": [1, 3],
            #         # colsample_bynode is not available in some xgboost builds.
            #         "clf__colsample_bytree": [0.7, 1.0],
            #         "clf__subsample": [0.8],
            #         # "clf__learning__rate": [0.05, 0.1],
            #         "clf__scale_pos_weight": [scale_pos_weight, 1.0],
            #     },
            # },
            # "XGB_GradientBoosting": {
            #     "pipe": make_pipeline(
            #         XGBClassifier(
            #             random_state=RANDOM_STATE,
            #             objective="binary:logistic",
            #             tree_method="hist",
            #             eval_metric="logloss",
            #             n_jobs=XGB_N_JOBS,
            #         )
            #     ),
            #     "params": {
            #         "features__cat__neural_vec__embedding_dims": [2, 3],
            #         "features__cat__neural_vec__lr": [0.01, 0.005],
            #         "features__cat__neural_vec__epochs": [50, 100],
            #         "clf__n_estimators": [50],  # , 100],
            #         "clf__max_depth": [3, 5],
            #         "clf__learning_rate": [0.05, 0.1],
            #         "clf__min_child_weight": [1, 3],
            #         "clf__subsample": [0.8],
            #         "clf__colsample_bytree": [0.8],
            #         "clf__reg_alpha": [0, 0.1],
            #         "clf__reg_lambda": [1, 5],
            #     },
            # },
            # "KNN": {
            #     "pipe": make_pipeline(KNeighborsClassifier()),
            #     "params": {
            #         "features__cat__neural_vec__embedding_dims": [2, 3],
            #         "features__cat__neural_vec__lr": [0.01],
            #         "features__cat__neural_vec__epochs": [50],
            #         "clf__n_neighbors": [5, 9, 15],
            #         "clf__weights": ["uniform", "distance"],
            #         "clf__metric": ["minkowski"],
            #         "clf__p": [1, 2],
            #     },
            # },
            "SVM": {
                "pipe": make_pipeline(
                    SVC(random_state=RANDOM_STATE, probability=True, cache_size=1000)
                ),
                "params": {
                    "features__cat__neural_vec__embedding_dims": [2],
                    "features__cat__neural_vec__lr": [0.01],
                    "features__cat__neural_vec__epochs": [50],
                    "clf__C": [1, 10],
                    "clf__kernel": ["rbf"],
                    "clf__gamma": ["scale", 0.01],
                },
            },
            # "LogisticRegression": {
            #     "pipe": make_pipeline(
            #         LogisticRegression(random_state=RANDOM_STATE, max_iter=10000, tol=1e-3)
            #     ),
            #     "params": {
            #         "features__cat__neural_vec__embedding_dims": [2, 3],
            #         "features__cat__neural_vec__lr": [0.01],
            #         "features__cat__neural_vec__epochs": [50],
            #         "clf__C": [0.1, 0.3, 1.0],
            #         "clf__solver": ["lbfgs"],  # same as saga...
            #     },
        },
    }
    return models


# ── Grid search loop ─────────────────────────────────────────
def run_grid_search(models, X_train, X_test, y_train, y_test):
    """
    Run GridSearchCV for every model. Returns (all_results, best_name, best_score).
    """
    all_results = {}
    failed_models = {}
    best_overall_name = None
    best_overall_score = -1
    # Avoid nested parallelism: outer joblib workers + inner model threads.
    # Keep GridSearch single-process and let model internals use CPU threads.
    grid_n_jobs = 1
    runtime_devices = resolve_runtime_devices()
    print("[Parallel] " f"GridSearch n_jobs={grid_n_jobs}, XGBoost n_jobs={XGB_N_JOBS}")
    print(
        "[Device] "
        f"profile={runtime_devices['profile']}, "
        f"torch={runtime_devices['torch_device']}, "
        f"xgboost={runtime_devices['xgb_device']}"
    )

    for name, cfg in models.items():
        print(f"\n{'=' * 60}")
        print(f"  Training: {name}")
        print(f"{'=' * 60}")
        t_start = time.perf_counter()

        X_search, y_search = X_train, y_train
        used_subsample = False

        # SVM is significantly slower; tune on a stratified subset then refit on full train.
        if name == "SVM":
            # For stratified split, test_size must be >= number of classes.
            n_samples = len(X_train)
            n_classes = len(np.unique(np.asarray(y_train)))
            min_test = max(2, n_classes)
            max_allowed = n_samples - min_test

            if max_allowed >= 2:
                svm_train_size = min(5000, max_allowed)
                sss = StratifiedShuffleSplit(
                    n_splits=1, train_size=svm_train_size, random_state=RANDOM_STATE
                )
                sub_idx, _ = next(sss.split(X_train, y_train))
                if hasattr(X_train, "iloc"):
                    X_search = X_train.iloc[sub_idx]
                else:
                    X_search = X_train[sub_idx]
                if hasattr(y_train, "iloc"):
                    y_search = y_train.iloc[sub_idx]
                else:
                    y_search = y_train[sub_idx]
                used_subsample = True
                print(f"  [SVM subsample for tuning: {len(y_search)} rows]")
            else:
                print("  [SVM subsample skipped: not enough rows for stratified split]")

        try:
            grid = GridSearchCV(
                cfg["pipe"],
                cfg["params"],
                cv=CV_STRATEGY,
                n_jobs=grid_n_jobs,
                verbose=1,
                scoring=GRIDSEARCH_SCORING,
                return_train_score=True,
                refit=True,
            )

            # eval_set + early_stopping_rounds only applies to XGBClassifier (gradient boosting).
            # For XGBRF (random forest/bagging) it has no effect — train=1.0 is expected there.
            if name == "XGB_GradientBoosting":
                grid.fit(X_search, y_search)
                print(
                    "  [Refitting XGB_GradientBoosting with early stopping on held-out val set...]"
                )
                best_clf = grid.best_estimator_
                from sklearn.model_selection import train_test_split as _tts
                from sklearn.pipeline import Pipeline as _Pipeline

                X_tr2, X_ev, y_tr2, y_ev = _tts(
                    X_train,
                    y_train,
                    test_size=0.1,
                    stratify=y_train,
                    random_state=RANDOM_STATE,
                )
                # Transform through ALL steps except clf (feat → sel → pre)
                pre_pipe = _Pipeline(best_clf.steps[:-1])
                X_tr2_tf = pre_pipe.transform(X_tr2)
                X_ev_tf = pre_pipe.transform(X_ev)
                X_tr2_tf = np.asarray(X_tr2_tf, dtype=np.float32)
                X_ev_tf = np.asarray(X_ev_tf, dtype=np.float32)
                y_tr2 = np.asarray(y_tr2, dtype=np.int32)
                y_ev = np.asarray(y_ev, dtype=np.int32)

                try:
                    best_clf.named_steps["clf"].set_params(early_stopping_rounds=20)
                    best_clf.named_steps["clf"].fit(
                        X_tr2_tf,
                        y_tr2,
                        eval_set=[(X_ev_tf, y_ev)],
                        verbose=False,
                    )
                except Exception as exc:
                    # Keep the already-fitted GridSearch estimator if early-stopping refit fails.
                    print(
                        "  [warn] Early-stopping refit failed; using GridSearch fitted estimator."
                    )
                    print(f"  [warn] {type(exc).__name__}: {exc}")
            else:
                grid.fit(X_search, y_search)

            if name == "SVM" and used_subsample:
                print("  [Refitting SVM best params on full training set...]")
                grid.best_estimator_.fit(X_train, y_train)

            y_pred = grid.predict(X_test)
            test_acc = accuracy_score(y_test, y_pred)
            test_bal_acc = balanced_accuracy_score(y_test, y_pred)
            class_labels = sorted(np.unique(np.asarray(y_test)))
            if len(class_labels) == 2:
                test_precision = precision_score(
                    y_test, y_pred, pos_label=class_labels[1], zero_division=0
                )
                test_recall_pos = recall_score(
                    y_test, y_pred, pos_label=class_labels[1], zero_division=0
                )
                test_recall_neg = recall_score(
                    y_test, y_pred, pos_label=class_labels[0], zero_division=0
                )
                test_f1 = f1_score(
                    y_test, y_pred, pos_label=class_labels[1], zero_division=0
                )
            else:
                test_precision = precision_score(
                    y_test, y_pred, average="weighted", zero_division=0
                )
                test_recall_pos = np.nan
                test_recall_neg = np.nan
                test_f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)

            y_pred_train = grid.predict(X_train)
            train_acc = accuracy_score(y_train, y_pred_train)
            elapsed = time.perf_counter() - t_start

            all_results[name] = {
                "grid": grid,
                "best_cv_score": grid.best_score_,
                "test_accuracy": test_acc,
                "test_balanced_accuracy": test_bal_acc,
                "test_precision": test_precision,
                "test_recall_pos": test_recall_pos,
                "test_recall_neg": test_recall_neg,
                "test_f1": test_f1,
                "train_accuracy": train_acc,
                "overfit_gap": train_acc - test_acc,
                "best_params": grid.best_params_,
                "y_pred": y_pred,
                "training_time_s": elapsed,
            }

            print(f"  Best CV {GRIDSEARCH_SCORING}:   {grid.best_score_:.4f}")
            print(f"  Train accuracy:     {train_acc:.4f}")
            print(f"  Test accuracy:      {test_acc:.4f}")
            print(f"  Test balanced acc:  {test_bal_acc:.4f}")
            print(f"  Test precision(+):  {test_precision:.4f}")
            if len(class_labels) == 2:
                print(f"  Test recall(+):     {test_recall_pos:.4f}")
                print(f"  Test recall(-):     {test_recall_neg:.4f}")
            print(f"  Test f1(+):         {test_f1:.4f}")
            print(f"  Overfit gap:        {train_acc - test_acc:+.4f}")
            print(f"  Training time:      {elapsed:.1f}s")
            print(f"  Best params: {grid.best_params_}")

            if test_acc > best_overall_score:
                best_overall_score = test_acc
                best_overall_name = name

            del grid.cv_results_["params"]
            gc.collect()
        except Exception as exc:
            failed_models[name] = f"{type(exc).__name__}: {exc}"
            print(f"  [error] {name} failed: {type(exc).__name__}: {exc}")
            traceback.print_exc()
            continue

    if failed_models:
        print("\n[warn] Some models failed during training:")
        for model_name, message in failed_models.items():
            print(f"  - {model_name}: {message}")

    if best_overall_name is None:
        raise RuntimeError(
            "No model completed successfully. "
            f"Failures: {failed_models if failed_models else 'unknown'}"
        )

    return all_results, best_overall_name, best_overall_score


# ── Summary table ────────────────────────────────────────────
def print_summary(all_results, best_name, best_score):
    print(f"\n\n{'=' * 70}")
    print("MODEL COMPARISON SUMMARY")
    print(f"{'=' * 70}")
    rows = []
    for name, res in all_results.items():
        rows.append(
            {
                "Model": name,
                "Best CV F1": f"{res['best_cv_score']:.4f}",
                "Train Acc": f"{res['train_accuracy']:.4f}",
                "Test Acc": f"{res['test_accuracy']:.4f}",
                "Test F1(+)": f"{res['test_f1']:.4f}",
                "Recall +": f"{res['test_recall_pos']:.4f}",
                "Recall -": f"{res['test_recall_neg']:.4f}",
                "Overfit Gap": f"{res['overfit_gap']:+.4f}",
                "Needs Scaling": False,
            }
        )
    summary_df = pd.DataFrame(rows).sort_values("Test Acc", ascending=False)
    print(summary_df.to_string(index=False))
    print(f"\n* Best model: {best_name}  (test acc = {best_score:.4f})")


# ── Confusion matrix + learning curve ────────────────────────
def evaluate_best(all_results, best_name, X_train, X_test, y_train, y_test):
    """Return cm, y_pred, y_proba, train_sizes, train_scores, val_scores."""
    best = all_results[best_name]
    clf = best["grid"]
    y_pred = best["y_pred"]
    y_proba = clf.predict_proba(X_test)

    labels = sorted(y_test.unique())
    cm = confusion_matrix(y_test, y_pred, labels=labels)
    cm_df = pd.DataFrame(
        cm, index=pd.Index(labels, name="True"), columns=pd.Index(labels, name="Pred")
    )
    print(f"\nConfusion Matrix - {best_name}:")
    print(cm_df)

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, digits=4, zero_division=0))
    if len(labels) == 2:
        recall_neg = recall_score(y_test, y_pred, pos_label=labels[0], zero_division=0)
        recall_pos = recall_score(y_test, y_pred, pos_label=labels[1], zero_division=0)
        print(f"Recall(-): {recall_neg:.4f} | Recall(+): {recall_pos:.4f}")
        print(f"Recall gap (- minus +): {recall_neg - recall_pos:+.4f}")

    print("\nComputing learning curve...")
    # learning_curve re-fits the estimator internally across CV folds without
    # an eval_set.  If early_stopping_rounds is set on the XGB clf it will
    # crash because no eval_set is provided.  Clone the best estimator and
    # remove early_stopping_rounds before passing it to learning_curve.
    from sklearn.base import clone as _clone

    lc_estimator = _clone(clf.best_estimator_)
    # Strip early_stopping_rounds if present (XGBClassifier only)
    clf_step = lc_estimator.named_steps.get("clf")
    if clf_step is not None and hasattr(clf_step, "early_stopping_rounds"):
        clf_step.set_params(early_stopping_rounds=None)

    train_sizes, train_scores, val_scores = learning_curve(
        lc_estimator,
        X_train,
        y_train,
        train_sizes=np.linspace(0.1, 1.0, 10),
        cv=5,
        n_jobs=1,
        verbose=2,
        scoring=LEARNING_CURVE_SCORING,
    )
    print("Learning curve computed.")

    return clf, cm, labels, y_pred, y_proba, train_sizes, train_scores, val_scores
