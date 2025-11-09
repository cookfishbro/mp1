"""
Feature-Rich + LightGBM Training Script
---------------------------------------

This script reuses the feature engineering pipeline from `train_feature_rich.py`
but trains an ensemble of aggressive LightGBM models (GBDT, DART, GOSS variants)
to further reduce SMAPE. Outputs include:

  - training_log_feature_rich_lgbm_*.txt
  - training_results_feature_rich_lgbm.json
  - submission_feature_rich_lgbm.csv
  - category_summary_lgbm.csv
  - feature_price_correlation_lgbm.csv
  - feature_sample_lgbm.csv

Requirements: train.csv, test.csv, sample_submission.csv present in working dir.
"""

import json
import time
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from scipy.sparse import hstack, csr_matrix

import lightgbm as lgb

# Reuse feature engineering utilities from the feature-rich pipeline
import train_feature_rich as fr

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

LOG_FILE = None


def log_print(message: str) -> None:
    print(message)
    if LOG_FILE is not None:
        LOG_FILE.write(message + "\n")
        LOG_FILE.flush()


# Ensure imported module uses our logger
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
    step_start = time.time()
    log_print("\n[2/8] Assembling engineered features ...")
    train_features = fr.assemble_features(train_df, "train")
    test_features = fr.assemble_features(test_df, "test")
    log_print(f"   feature dims -> train {train_features.shape}, test {test_features.shape}")

    categorical_cols = [col for col in train_features.columns if train_features[col].dtype == "object"]
    numeric_cols = [col for col in train_features.columns if col not in categorical_cols]

    # Text cleaning + tokenisation
    step_start = time.time()
    log_print("\n[3/8] Cleaning and tokenising text ...")
    train_clean = train_df["name"].fillna("").apply(fr.clean_for_tfidf)
    test_clean = test_df["name"].fillna("").apply(fr.clean_for_tfidf)
    train_tokenised = train_clean.apply(fr.tokenize_with_jieba)
    test_tokenised = test_clean.apply(fr.tokenize_with_jieba)

    # TF-IDF vectorisation
    step_start = time.time()
    log_print("\n[4/8] Building TF-IDF embeddings ...")
    word_vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=5,
        max_features=22000,
        sublinear_tf=True
    )
    char_vectorizer = TfidfVectorizer(
        analyzer="char",
        ngram_range=(2, 5),
        min_df=5,
        max_features=14000,
        sublinear_tf=True
    )
    X_word = word_vectorizer.fit_transform(train_tokenised)
    X_word_test = word_vectorizer.transform(test_tokenised)
    X_char = char_vectorizer.fit_transform(train_clean)
    X_char_test = char_vectorizer.transform(test_clean)

    # Dimensionality reduction
    step_start = time.time()
    log_print("\n[5/8] Reducing TF-IDF via SVD ...")
    svd_word, word_reduced = fr.safe_truncated_svd(X_word, 180, RANDOM_STATE)
    word_reduced_test = svd_word.transform(X_word_test)
    svd_char, char_reduced = fr.safe_truncated_svd(X_char, 120, RANDOM_STATE)
    char_reduced_test = svd_char.transform(X_char_test)

    # Numeric features scaling
    log_print("\n[6/8] Preparing dense matrices ...")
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


def train_lightgbm_models(dense_train, y, train_idx, val_idx):
    log_print("\n[7/8] Training LightGBM models ...")
    X_train, X_val = dense_train[train_idx], dense_train[val_idx]
    y_train, y_val = y[train_idx], y[val_idx]
    y_train_log = np.log1p(y_train)

    model_configs = [
        {
            "name": "lgbm_depth8_leaves128",
            "params": {
                "objective": "regression",
                "metric": "rmse",
                "learning_rate": 0.03,
                "n_estimators": 3800,
                "num_leaves": 128,
                "max_depth": 8,
                "subsample": 0.85,
                "colsample_bytree": 0.85,
                "reg_alpha": 0.2,
                "reg_lambda": 0.6,
                "min_child_samples": 18,
                "n_jobs": -1,
                "random_state": RANDOM_STATE
            }
        },
        {
            "name": "lgbm_depth10_leaves192",
            "params": {
                "objective": "regression",
                "metric": "rmse",
                "learning_rate": 0.025,
                "n_estimators": 4200,
                "num_leaves": 192,
                "max_depth": 10,
                "subsample": 0.8,
                "colsample_bytree": 0.9,
                "reg_alpha": 0.15,
                "reg_lambda": 0.5,
                "min_child_samples": 14,
                "n_jobs": -1,
                "random_state": RANDOM_STATE + 11
            }
        },
        {
            "name": "lgbm_depth12_leaves256",
            "params": {
                "objective": "regression",
                "metric": "rmse",
                "learning_rate": 0.02,
                "n_estimators": 4800,
                "num_leaves": 256,
                "max_depth": 12,
                "subsample": 0.75,
                "colsample_bytree": 0.92,
                "reg_alpha": 0.1,
                "reg_lambda": 0.45,
                "min_child_samples": 10,
                "n_jobs": -1,
                "random_state": RANDOM_STATE + 23
            }
        },
        {
            "name": "lgbm_goss_depth10",
            "params": {
                "boosting_type": "goss",
                "objective": "regression",
                "metric": "rmse",
                "learning_rate": 0.03,
                "n_estimators": 3600,
                "num_leaves": 160,
                "max_depth": 10,
                "colsample_bytree": 0.85,
                "reg_alpha": 0.25,
                "reg_lambda": 0.55,
                "min_child_samples": 16,
                "n_jobs": -1,
                "random_state": RANDOM_STATE + 37
            }
        },
        {
            "name": "lgbm_dart_depth9",
            "params": {
                "boosting_type": "dart",
                "objective": "regression",
                "metric": "rmse",
                "learning_rate": 0.035,
                "n_estimators": 4000,
                "num_leaves": 140,
                "max_depth": 9,
                "subsample": 0.85,
                "colsample_bytree": 0.8,
                "drop_rate": 0.1,
                "skip_drop": 0.6,
                "reg_alpha": 0.2,
                "reg_lambda": 0.6,
                "min_child_samples": 16,
                "n_jobs": -1,
                "random_state": RANDOM_STATE + 51
            }
        }
    ]

    results = {}
    trained_models = {}

    for cfg in model_configs:
        log_print(f"   > Training {cfg['name']} ...")
        model = lgb.LGBMRegressor(**cfg["params"])
        callbacks = [lgb.early_stopping(200, verbose=False)]
        model.fit(
            X_train,
            y_train_log,
            eval_set=[(X_val, np.log1p(y_val))],
            callbacks=callbacks
        )
        best_iter = model.best_iteration_ or model.n_estimators
        val_pred = np.expm1(model.predict(X_val, num_iteration=best_iter))
        val_pred = np.clip(val_pred, 1.0, None)
        metrics = {
            "val_smape": smape(y_val, val_pred),
            "val_mae": float(np.mean(np.abs(y_val - val_pred))),
            "best_iteration": int(best_iter)
        }
        log_print(f"      SMAPE {metrics['val_smape']:.3f}%  |  MAE {metrics['val_mae']:.2f}  |  iters {best_iter}")
        results[cfg["name"]] = metrics
        trained_models[cfg["name"]] = model

    return results, trained_models, model_configs


def main():
    global LOG_FILE

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    LOG_FILE = open(f"training_log_feature_rich_lgbm_{timestamp}.txt", "w", encoding="utf-8")

    start_time = time.time()
    log_print("=" * 90)
    log_print("FEATURE-RICH + LIGHTGBM PRICE PREDICTION")
    log_print("=" * 90)
    log_print(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    # 1. Load data
    step_start = time.time()
    log_print("\n[1/8] Loading data ...")
    train_df = pd.read_csv("train.csv").reset_index(drop=True)
    test_df = pd.read_csv("test.csv").reset_index(drop=True)
    log_print(f"   train shape: {train_df.shape}, test shape: {test_df.shape}")
    log_print(f"   price range: {train_df['price'].min()} - {train_df['price'].max()}")
    log_print(f"   Step time  : {format_seconds(time.time() - step_start)}")

    matrices = build_dense_matrices(train_df, test_df)
    dense_train = matrices["dense_train"]
    dense_test = matrices["dense_test"]
    train_features = matrices["train_features"]
    numeric_cols = matrices["numeric_cols"]

    # Train/validation split
    step_start = time.time()
    log_print("\n[7/8] Creating validation split ...")
    y = train_df["price"].values
    price_bins = pd.qcut(train_df["price"], q=20, labels=False, duplicates="drop")
    train_idx, val_idx = train_test_split(
        np.arange(len(train_df)),
        test_size=0.15,
        random_state=RANDOM_STATE,
        stratify=price_bins
    )
    log_print(f"   train size: {len(train_idx)}, val size: {len(val_idx)}")

    results, trained_models, model_configs = train_lightgbm_models(dense_train, y, train_idx, val_idx)

    best_name = min(results, key=lambda k: results[k]["val_smape"])
    best_metrics = results[best_name]
    log_print(f"\nBest model: {best_name}  |  SMAPE {best_metrics['val_smape']:.3f}%")

    with open("training_results_feature_rich_lgbm.json", "w", encoding="utf-8") as f:
        json.dump({"models": results, "best_model": {"name": best_name, "metrics": best_metrics}}, f, indent=2)

    # Retrain best model on full data
    log_print("\n[8/8] Training best model on full dataset ...")
    best_cfg = next(cfg for cfg in model_configs if cfg["name"] == best_name)
    final_model = lgb.LGBMRegressor(**best_cfg["params"])
    callbacks = [lgb.early_stopping(200, verbose=False)]
    final_model.fit(
        dense_train,
        np.log1p(y),
        eval_set=[(dense_train[val_idx], np.log1p(y[val_idx]))],
        callbacks=callbacks
    )
    best_iter = final_model.best_iteration_ or final_model.n_estimators
    test_pred = np.expm1(final_model.predict(dense_test, num_iteration=best_iter))
    test_pred = np.clip(test_pred, 1.0, None)

    submission = pd.DataFrame({
        "name": test_df["name"],
        "price": test_pred
    })
    submission.to_csv("submission_feature_rich_lgbm.csv", index=False)
    log_print("   submission_feature_rich_lgbm.csv written")

    # Analytics similar to original pipeline
    category_summary = train_df.assign(primary_category=train_features["primary_category"]).groupby("primary_category")["price"].agg(["count", "mean", "median", "std", "min", "max"]).sort_values("mean", ascending=False)
    category_summary.to_csv("category_summary_lgbm.csv")
    log_print("   category_summary_lgbm.csv written")

    corr_series = train_features[numeric_cols].corrwith(train_df["price"])
    corr_series.sort_values(key=lambda s: np.abs(s), ascending=False).to_csv("feature_price_correlation_lgbm.csv", header=["correlation"])
    log_print("   feature_price_correlation_lgbm.csv written")

    train_features.head(200).to_csv("feature_sample_lgbm.csv", index=False)
    log_print("   feature_sample_lgbm.csv written")

    log_print("\n" + "=" * 90)
    log_print("PIPELINE COMPLETE")
    log_print(f"Total runtime: {format_seconds(time.time() - start_time)}")
    log_print("Outputs:")
    log_print("  - submission_feature_rich_lgbm.csv")
    log_print("  - training_results_feature_rich_lgbm.json")
    log_print("  - category_summary_lgbm.csv")
    log_print("  - feature_price_correlation_lgbm.csv")
    log_print("  - feature_sample_lgbm.csv")
    log_print("  - training_log_feature_rich_lgbm_*.txt")
    log_print("=" * 90)

    if LOG_FILE is not None:
        LOG_FILE.close()


if __name__ == "__main__":
    main()
