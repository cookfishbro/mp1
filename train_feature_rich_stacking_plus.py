"""
Feature-Rich Stacking+ Training Script
--------------------------------------

This variant expands on the stacking pipeline by diversifying base LightGBM
configurations, adding multiple ridge meta-variants, and combining two
second-level learners (LightGBM + Ridge) to push SMAPE lower.

Outputs
=======
  - training_log_feature_rich_stacking_plus_*.txt
  - training_results_feature_rich_stacking_plus.json
  - submission_feature_rich_stacking_plus.csv
  - stacking_plus_level1_oof_*.csv
  - stacking_plus_level1_test_*.csv
  - category_summary_stacking_plus.csv
  - feature_sample_stacking_plus.csv

Data Requirements: train.csv, test.csv, sample_submission.csv present in cwd.
"""

import json
import time
from datetime import datetime

import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

import lightgbm as lgb

import train_feature_rich as fr


RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

LOG_FILE = None


def log_print(message: str) -> None:
    print(message)
    if LOG_FILE is not None:
        LOG_FILE.write(message + "\n")
        LOG_FILE.flush()


fr.log_print = log_print


def format_seconds(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.1f}s"
    if seconds < 3600:
        return f"{seconds/60:.1f}m"
    return f"{seconds/3600:.2f}h"


def smape(y_true, y_pred):
    y_true = np.array(y_true)
    y_pred = np.clip(np.array(y_pred), 1.0, None)
    numerator = np.abs(y_true - y_pred)
    denominator = (np.abs(y_true) + np.abs(y_pred)) / 2.0
    with np.errstate(divide="ignore", invalid="ignore"):
        smape_values = numerator / denominator
    smape_values[denominator == 0] = 0
    return 100 * np.nanmean(smape_values)


def build_dense_matrices(train_df, test_df):
    log_print("\n[2/11] Assembling engineered features ...")
    train_features = fr.assemble_features(train_df, "train")
    test_features = fr.assemble_features(test_df, "test")
    log_print(f"   feature dims -> train {train_features.shape}, test {test_features.shape}")

    categorical_cols = [col for col in train_features.columns if train_features[col].dtype == "object"]
    numeric_cols = [col for col in train_features.columns if col not in categorical_cols]

    log_print("\n[3/11] Cleaning & tokenising text ...")
    train_clean = train_df["name"].fillna("").apply(fr.clean_for_tfidf)
    test_clean = test_df["name"].fillna("").apply(fr.clean_for_tfidf)
    train_tokenised = train_clean.apply(fr.tokenize_with_jieba)
    test_tokenised = test_clean.apply(fr.tokenize_with_jieba)

    log_print("\n[4/11] Building TF-IDF embeddings ...")
    word_vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=4,
        max_features=26000,
        sublinear_tf=True
    )
    char_vectorizer = TfidfVectorizer(
        analyzer="char",
        ngram_range=(2, 5),
        min_df=4,
        max_features=16000,
        sublinear_tf=True
    )
    X_word = word_vectorizer.fit_transform(train_tokenised)
    X_word_test = word_vectorizer.transform(test_tokenised)
    X_char = char_vectorizer.fit_transform(train_clean)
    X_char_test = char_vectorizer.transform(test_clean)

    log_print("\n[5/11] Reducing TF-IDF via SVD ...")
    svd_word, word_reduced = fr.safe_truncated_svd(X_word, 220, RANDOM_STATE)
    word_reduced_test = svd_word.transform(X_word_test)
    svd_char, char_reduced = fr.safe_truncated_svd(X_char, 150, RANDOM_STATE)
    char_reduced_test = svd_char.transform(X_char_test)

    log_print("\n[6/11] Standardising numeric features ...")
    train_numeric = train_features[numeric_cols].astype(np.float32).values
    test_numeric = test_features[numeric_cols].astype(np.float32).values
    scaler = StandardScaler(with_mean=True)
    train_numeric_scaled = scaler.fit_transform(train_numeric)
    test_numeric_scaled = scaler.transform(test_numeric)

    dense_train = np.hstack([train_numeric_scaled, word_reduced, char_reduced]).astype(np.float32)
    dense_test = np.hstack([test_numeric_scaled, word_reduced_test, char_reduced_test]).astype(np.float32)

    sparse_train = hstack([X_word, X_char]).tocsr()
    sparse_test = hstack([X_word_test, X_char_test]).tocsr()

    log_print(f"   dense shape: {dense_train.shape}")
    log_print(f"   sparse shape: {sparse_train.shape}")

    return {
        "dense_train": dense_train,
        "dense_test": dense_test,
        "sparse_train": sparse_train,
        "sparse_test": sparse_test,
        "numeric_cols": numeric_cols,
        "train_features": train_features,
        "test_features": test_features
    }


def generate_price_bins(prices: pd.Series, q: int = 28):
    return pd.qcut(prices, q=q, labels=False, duplicates="drop")


def base_model_configs():
    cfgs = []
    cfgs.extend([
        {
            "name": "lgbm_gbdt_depth11_leaves240",
            "type": "lightgbm",
            "params": {
                "objective": "regression",
                "metric": "rmse",
                "learning_rate": 0.022,
                "n_estimators": 5600,
                "num_leaves": 240,
                "max_depth": 11,
                "subsample": 0.8,
                "colsample_bytree": 0.92,
                "min_child_samples": 14,
                "reg_alpha": 0.2,
                "reg_lambda": 0.45,
                "min_split_gain": 0.01,
                "n_jobs": -1,
                "random_state": RANDOM_STATE + 13
            }
        },
        {
            "name": "lgbm_gbdt_depth8_leaves110",
            "type": "lightgbm",
            "params": {
                "objective": "regression",
                "metric": "rmse",
                "learning_rate": 0.035,
                "n_estimators": 4200,
                "num_leaves": 110,
                "max_depth": 8,
                "subsample": 0.88,
                "colsample_bytree": 0.78,
                "min_child_samples": 18,
                "reg_alpha": 0.25,
                "reg_lambda": 0.65,
                "n_jobs": -1,
                "random_state": RANDOM_STATE + 21
            }
        },
        {
            "name": "lgbm_gbdt_depth13_leaves320",
            "type": "lightgbm",
            "params": {
                "objective": "regression",
                "metric": "rmse",
                "learning_rate": 0.018,
                "n_estimators": 6200,
                "num_leaves": 320,
                "max_depth": 13,
                "subsample": 0.7,
                "colsample_bytree": 0.94,
                "min_child_samples": 10,
                "reg_alpha": 0.14,
                "reg_lambda": 0.4,
                "n_jobs": -1,
                "random_state": RANDOM_STATE + 33
            }
        },
        {
            "name": "lgbm_gbdt_depth7_leaves72_highreg",
            "type": "lightgbm",
            "params": {
                "objective": "regression",
                "metric": "rmse",
                "learning_rate": 0.045,
                "n_estimators": 3600,
                "num_leaves": 72,
                "max_depth": 7,
                "subsample": 0.92,
                "colsample_bytree": 0.7,
                "min_child_samples": 26,
                "reg_alpha": 0.35,
                "reg_lambda": 0.9,
                "n_jobs": -1,
                "random_state": RANDOM_STATE + 57
            }
        },
        {
            "name": "lgbm_goss_depth11_leaves200",
            "type": "lightgbm",
            "params": {
                "boosting_type": "goss",
                "objective": "regression",
                "metric": "rmse",
                "learning_rate": 0.025,
                "n_estimators": 4200,
                "num_leaves": 200,
                "max_depth": 11,
                "colsample_bytree": 0.85,
                "min_child_samples": 16,
                "reg_alpha": 0.3,
                "reg_lambda": 0.6,
                "n_jobs": -1,
                "random_state": RANDOM_STATE + 71
            }
        },
        {
            "name": "lgbm_dart_depth10_leaves160",
            "type": "lightgbm",
            "params": {
                "boosting_type": "dart",
                "objective": "regression",
                "metric": "rmse",
                "learning_rate": 0.026,
                "n_estimators": 5200,
                "num_leaves": 160,
                "max_depth": 10,
                "subsample": 0.82,
                "colsample_bytree": 0.82,
                "drop_rate": 0.1,
                "skip_drop": 0.5,
                "min_child_samples": 18,
                "reg_alpha": 0.22,
                "reg_lambda": 0.55,
                "n_jobs": -1,
                "random_state": RANDOM_STATE + 83
            }
        },
        {
            "name": "lgbm_rf_depth9_leaves190",
            "type": "lightgbm",
            "params": {
                "boosting_type": "rf",
                "objective": "regression",
                "metric": "rmse",
                "learning_rate": 0.05,
                "n_estimators": 2200,
                "num_leaves": 190,
                "max_depth": 9,
                "subsample": 0.85,
                "subsample_freq": 1,
                "feature_fraction": 0.8,
                "bagging_fraction": 0.85,
                "bagging_freq": 1,
                "reg_alpha": 0.18,
                "reg_lambda": 0.5,
                "min_child_samples": 20,
                "n_jobs": -1,
                "random_state": RANDOM_STATE + 95
            }
        },
        {
            "name": "lgbm_gbdt_depth9_leaves180_seed2",
            "type": "lightgbm",
            "params": {
                "objective": "regression",
                "metric": "rmse",
                "learning_rate": 0.03,
                "n_estimators": 4800,
                "num_leaves": 180,
                "max_depth": 9,
                "subsample": 0.83,
                "colsample_bytree": 0.89,
                "min_child_samples": 15,
                "reg_alpha": 0.18,
                "reg_lambda": 0.52,
                "n_jobs": -1,
                "random_state": RANDOM_STATE + 123
            }
        },
    ])

    cfgs.extend([
        {
            "name": "ridge_alpha2_sparse",
            "type": "ridge",
            "params": {"alpha": 2.0}
        },
        {
            "name": "ridge_alpha5_sparse",
            "type": "ridge",
            "params": {"alpha": 5.0}
        },
        {
            "name": "ridge_alpha9_sparse",
            "type": "ridge",
            "params": {"alpha": 9.0}
        },
    ])
    return cfgs


def train_level_one_models(dense_train, dense_test, sparse_train, sparse_test, y, price_bins, n_splits=7):
    log_print("\n[9/11] Training level-one base models ...")

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    folds = list(skf.split(dense_train, price_bins))

    cfgs = base_model_configs()
    oof_predictions = {cfg["name"]: np.zeros(len(y), dtype=np.float32) for cfg in cfgs}
    test_predictions = {cfg["name"]: np.zeros(dense_test.shape[0], dtype=np.float32) for cfg in cfgs}
    model_results = {}

    for cfg in cfgs:
        name = cfg["name"]
        log_print(f"   > Base model {name}")
        fold_metrics = []
        fold_timer_start = time.time()

        for fold_id, (train_idx, val_idx) in enumerate(folds, start=1):
            fold_start = time.time()
            X_train_dense = dense_train[train_idx]
            X_val_dense = dense_train[val_idx]
            y_train = y[train_idx]
            y_val = y[val_idx]

            if cfg["type"] == "lightgbm":
                model = lgb.LGBMRegressor(**cfg["params"])
                callbacks = [lgb.early_stopping(300, verbose=False)]
                model.fit(
                    X_train_dense,
                    np.log1p(y_train),
                    eval_set=[(X_val_dense, np.log1p(y_val))],
                    callbacks=callbacks
                )
                best_iter = model.best_iteration_ or model.n_estimators
                val_pred = np.expm1(model.predict(X_val_dense, num_iteration=best_iter))
                val_pred = np.clip(val_pred, 1.0, None)
                fold_test_pred = np.expm1(model.predict(dense_test, num_iteration=best_iter))
                fold_test_pred = np.clip(fold_test_pred, 1.0, None)
            elif cfg["type"] == "ridge":
                model = Ridge(alpha=cfg["params"]["alpha"], fit_intercept=True)
                model.fit(sparse_train[train_idx], np.log1p(y_train))
                val_pred = np.expm1(model.predict(sparse_train[val_idx]))
                val_pred = np.clip(val_pred, 1.0, None)
                fold_test_pred = np.expm1(model.predict(sparse_test))
                fold_test_pred = np.clip(fold_test_pred, 1.0, None)
                best_iter = None
            else:
                raise ValueError(f"Unsupported model type {cfg['type']}")

            oof_predictions[name][val_idx] = val_pred.astype(np.float32)
            test_predictions[name] += (fold_test_pred / n_splits).astype(np.float32)

            duration = time.time() - fold_start
            fold_metric = {
                "fold": fold_id,
                "smape": float(smape(y_val, val_pred)),
                "mae": float(mean_absolute_error(y_val, val_pred)),
                "rmse": float(np.sqrt(mean_squared_error(y_val, val_pred))),
                "duration_seconds": float(duration)
            }
            if best_iter is not None:
                fold_metric["best_iteration"] = int(best_iter)
            fold_metrics.append(fold_metric)
            log_print(
                "      Fold {} | SMAPE {:.3f}% | MAE {:.2f} | RMSE {:.2f} | {}".format(
                    fold_id,
                    fold_metric["smape"],
                    fold_metric["mae"],
                    fold_metric["rmse"],
                    format_seconds(duration)
                )
            )

        total_dur = time.time() - fold_timer_start
        oof_smape = float(smape(y, oof_predictions[name]))
        oof_mae = float(mean_absolute_error(y, oof_predictions[name]))
        oof_rmse = float(np.sqrt(mean_squared_error(y, oof_predictions[name])))

        model_results[name] = {
            "fold_metrics": fold_metrics,
            "oof_smape": oof_smape,
            "oof_mae": oof_mae,
            "oof_rmse": oof_rmse,
            "total_duration_seconds": float(total_dur),
            "config": cfg["params"],
        }
        log_print(f"      OOF SMAPE {oof_smape:.3f}% | MAE {oof_mae:.2f} | RMSE {oof_rmse:.2f} | total {format_seconds(total_dur)}")

    base_model_names = [cfg["name"] for cfg in cfgs]
    return model_results, oof_predictions, test_predictions, base_model_names


def train_meta_learners(stack_train, stack_test, y, price_bins, base_model_names, n_splits=7):
    log_print("\n[10/11] Training meta learners ...")

    scaler = StandardScaler()
    stack_train_scaled = scaler.fit_transform(stack_train)
    stack_test_scaled = scaler.transform(stack_test)

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE + 111)
    folds = list(skf.split(stack_train_scaled, price_bins))

    # LightGBM meta learner
    meta_params = {
        "objective": "regression",
        "metric": "rmse",
        "learning_rate": 0.018,
        "n_estimators": 3600,
        "num_leaves": 80,
        "max_depth": -1,
        "subsample": 0.9,
        "colsample_bytree": 0.92,
        "min_child_samples": 8,
        "reg_alpha": 0.1,
        "reg_lambda": 0.38,
        "n_jobs": -1,
        "random_state": RANDOM_STATE + 207
    }

    meta_oof = np.zeros(len(y), dtype=np.float32)
    meta_test_pred = np.zeros(stack_test.shape[0], dtype=np.float32)
    meta_fold_metrics = []
    best_iters = []

    for fold_id, (train_idx, val_idx) in enumerate(folds, start=1):
        fold_start = time.time()
        log_print(f"   > Meta LGB fold {fold_id}/{n_splits}")

        model = lgb.LGBMRegressor(**meta_params)
        callbacks = [lgb.early_stopping(250, verbose=False)]
        model.fit(
            stack_train_scaled[train_idx],
            np.log1p(y[train_idx]),
            eval_set=[(stack_train_scaled[val_idx], np.log1p(y[val_idx]))],
            callbacks=callbacks
        )

        best_iter = model.best_iteration_ or model.n_estimators
        best_iters.append(best_iter)

        val_pred = np.expm1(model.predict(stack_train_scaled[val_idx], num_iteration=best_iter))
        val_pred = np.clip(val_pred, 1.0, None)
        meta_oof[val_idx] = val_pred.astype(np.float32)

        fold_test_pred = np.expm1(model.predict(stack_test_scaled, num_iteration=best_iter))
        fold_test_pred = np.clip(fold_test_pred, 1.0, None)
        meta_test_pred += (fold_test_pred / n_splits).astype(np.float32)

        duration = time.time() - fold_start
        fold_metric = {
            "fold": fold_id,
            "smape": float(smape(y[val_idx], val_pred)),
            "mae": float(mean_absolute_error(y[val_idx], val_pred)),
            "rmse": float(np.sqrt(mean_squared_error(y[val_idx], val_pred))),
            "best_iteration": int(best_iter),
            "duration_seconds": float(duration)
        }
        meta_fold_metrics.append(fold_metric)
        log_print(
            "      SMAPE {:.3f}% | MAE {:.2f} | RMSE {:.2f} | {}".format(
                fold_metric["smape"],
                fold_metric["mae"],
                fold_metric["rmse"],
                format_seconds(duration)
            )
        )

    meta_oof_smape = float(smape(y, meta_oof))
    meta_oof_mae = float(mean_absolute_error(y, meta_oof))
    meta_oof_rmse = float(np.sqrt(mean_squared_error(y, meta_oof)))

    avg_best_iter = int(np.round(np.mean(best_iters))) if best_iters else meta_params["n_estimators"]
    final_meta_model = lgb.LGBMRegressor(**meta_params)
    final_meta_model.set_params(n_estimators=avg_best_iter)
    final_meta_model.fit(stack_train_scaled, np.log1p(y))
    final_meta_pred = np.expm1(final_meta_model.predict(stack_test_scaled))
    final_meta_pred = np.clip(final_meta_pred, 1.0, None).astype(np.float32)

    lgbm_meta_result = {
        "fold_metrics": meta_fold_metrics,
        "oof_smape": meta_oof_smape,
        "oof_mae": meta_oof_mae,
        "oof_rmse": meta_oof_rmse,
        "avg_best_iteration": avg_best_iter,
    }

    # Ridge meta learner on stacked predictions (log-space regression)
    log_print("   > Training Ridge meta ...")
    ridge_meta = Ridge(alpha=1.5, fit_intercept=True)
    ridge_meta.fit(stack_train_scaled, np.log1p(y))
    ridge_meta_oof_log = ridge_meta.predict(stack_train_scaled)
    ridge_meta_oof = np.clip(np.expm1(ridge_meta_oof_log), 1.0, None)
    ridge_meta_test = np.clip(np.expm1(ridge_meta.predict(stack_test_scaled)), 1.0, None)

    ridge_meta_result = {
        "oof_smape": float(smape(y, ridge_meta_oof)),
        "oof_mae": float(mean_absolute_error(y, ridge_meta_oof)),
        "oof_rmse": float(np.sqrt(mean_squared_error(y, ridge_meta_oof)))
    }

    log_print(
        "      Ridge meta OOF SMAPE {:.3f}% | MAE {:.2f} | RMSE {:.2f}".format(
            ridge_meta_result["oof_smape"],
            ridge_meta_result["oof_mae"],
            ridge_meta_result["oof_rmse"]
        )
    )

    feature_importances = None
    if meta_fold_metrics:
        # use final_meta_model feature importances
        feature_importances = {
            base_model_names[idx]: float(final_meta_model.feature_importances_[idx])
            for idx in range(len(base_model_names))
        }

    blended_test_pred = 0.6 * meta_test_pred + 0.4 * ridge_meta_test
    blended_test_pred = np.clip(blended_test_pred, 1.0, None)

    meta_summary = {
        "lightgbm_meta": lgbm_meta_result,
        "ridge_meta": ridge_meta_result,
        "feature_importances": feature_importances
    }

    return {
        "meta_summary": meta_summary,
        "meta_oof_lgbm": meta_oof,
        "meta_test_lgbm_cv": meta_test_pred,
        "meta_test_lgbm_full": final_meta_pred,
        "meta_test_ridge": ridge_meta_test,
        "blend_test": blended_test_pred,
        "blend_weights": {"lgbm_cv_mean": 0.6, "ridge_meta": 0.4},
        "ridge_meta_model": ridge_meta,
        "lgbm_final_model": final_meta_model,
        "stack_train_scaled": stack_train_scaled,
        "stack_test_scaled": stack_test_scaled
    }


def save_level_one_predictions(train_df, test_df, oof_predictions, test_predictions, meta_oof, meta_test, base_model_names, timestamp):
    oof_df = pd.DataFrame({
        "name": train_df["name"],
        "price": train_df["price"],
    })
    test_df_out = pd.DataFrame({
        "name": test_df["name"]
    })

    for name in base_model_names:
        oof_df[f"pred_{name}"] = oof_predictions[name]
        test_df_out[f"pred_{name}"] = test_predictions[name]

    oof_df["pred_meta_lgbm"] = meta_oof
    test_df_out["pred_meta_lgbm"] = meta_test

    oof_path = f"stacking_plus_level1_oof_{timestamp}.csv"
    test_path = f"stacking_plus_level1_test_{timestamp}.csv"

    oof_df.to_csv(oof_path, index=False)
    test_df_out.to_csv(test_path, index=False)

    log_print(f"   Saved stacking level-one OOF -> {oof_path}")
    log_print(f"   Saved stacking level-one test -> {test_path}")


def main():
    global LOG_FILE

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    LOG_FILE = open(f"training_log_feature_rich_stacking_plus_{timestamp}.txt", "w", encoding="utf-8")

    run_start = time.time()
    log_print("=" * 96)
    log_print("FEATURE-RICH STACKING PLUS PIPELINE")
    log_print("=" * 96)
    log_print(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    step_start = time.time()
    log_print("\n[1/11] Loading data ...")
    train_df = pd.read_csv("train.csv").reset_index(drop=True)
    test_df = pd.read_csv("test.csv").reset_index(drop=True)
    log_print(f"   train shape: {train_df.shape}, test shape: {test_df.shape}")
    log_print(f"   price range: {train_df['price'].min()} - {train_df['price'].max()}")
    log_print(f"   Step time  : {format_seconds(time.time() - step_start)}")

    matrices = build_dense_matrices(train_df, test_df)
    dense_train = matrices["dense_train"]
    dense_test = matrices["dense_test"]
    sparse_train = matrices["sparse_train"]
    sparse_test = matrices["sparse_test"]
    train_features = matrices["train_features"]
    test_features = matrices["test_features"]
    numeric_cols = matrices["numeric_cols"]

    log_print("\n[7/11] Preparing stratified folds ...")
    y = train_df["price"].values.astype(np.float64)
    price_bins = generate_price_bins(train_df["price"], q=28)
    log_print(f"   Stratification bins: {len(np.unique(price_bins))}")

    base_results, oof_predictions, test_predictions, base_model_names = train_level_one_models(
        dense_train,
        dense_test,
        sparse_train,
        sparse_test,
        y,
        price_bins,
        n_splits=7
    )

    stack_train = np.column_stack([oof_predictions[name] for name in base_model_names])
    stack_test = np.column_stack([test_predictions[name] for name in base_model_names])

    meta_outputs = train_meta_learners(
        stack_train,
        stack_test,
        y,
        price_bins,
        base_model_names,
        n_splits=7
    )

    final_test_pred = meta_outputs["blend_test"]
    final_test_pred = np.clip(final_test_pred, 1.0, None)

    save_level_one_predictions(
        train_df,
        test_df,
        oof_predictions,
        test_predictions,
        meta_outputs["meta_oof_lgbm"],
        meta_outputs["meta_test_lgbm_cv"],
        base_model_names,
        timestamp
    )

    log_print("\n[11/11] Generating outputs ...")

    submission = pd.DataFrame({
        "name": test_df["name"],
        "price": final_test_pred
    })
    submission_path = "submission_feature_rich_stacking_plus.csv"
    submission.to_csv(submission_path, index=False)
    log_print(f"   Submission written -> {submission_path}")

    category_summary = train_df.assign(primary_category=train_features["primary_category"]).groupby("primary_category")["price"].agg(["count", "mean", "median", "std", "min", "max"]).sort_values("mean", ascending=False)
    category_summary_path = "category_summary_stacking_plus.csv"
    category_summary.to_csv(category_summary_path)
    log_print(f"   Category summary written -> {category_summary_path}")

    train_features.head(200).to_csv("feature_sample_stacking_plus.csv", index=False)
    log_print("   feature_sample_stacking_plus.csv written")

    results_payload = {
        "timestamp": timestamp,
        "base_models": base_results,
        "meta": meta_outputs["meta_summary"],
        "base_model_order": base_model_names,
        "meta_oof_smape": float(smape(y, meta_outputs["meta_oof_lgbm"])),
        "blend_weights": meta_outputs["blend_weights"],
        "submission_path": submission_path,
    }

    with open("training_results_feature_rich_stacking_plus.json", "w", encoding="utf-8") as f:
        json.dump(results_payload, f, indent=2)
    log_print("   training_results_feature_rich_stacking_plus.json written")

    log_print("\n" + "=" * 96)
    log_print("PIPELINE COMPLETE")
    log_print(f"Total runtime: {format_seconds(time.time() - run_start)}")
    log_print("Outputs:")
    log_print("  - submission_feature_rich_stacking_plus.csv")
    log_print("  - training_results_feature_rich_stacking_plus.json")
    log_print("  - category_summary_stacking_plus.csv")
    log_print("  - feature_sample_stacking_plus.csv")
    log_print("  - stacking_plus_level1_oof_*.csv")
    log_print("  - stacking_plus_level1_test_*.csv")
    log_print("  - training_log_feature_rich_stacking_plus_*.txt")
    log_print("=" * 96)

    if LOG_FILE is not None:
        LOG_FILE.close()


if __name__ == "__main__":
    main()


