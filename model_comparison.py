"""
model_comparison.py — 四模型对比实验

对比算法:
  1. RandomForest  — 当前方案（基线）
  2. LightGBM      — 推荐方案
  3. XGBoost       — 备选方案
  4. LogisticRegression — 线性基线

评估维度:
  - AUC-ROC / AUC-PR
  - Precision / Recall / F1
  - 混淆矩阵 (TP/TN/FP/FN)
  - 训练耗时
  - 模型文件大小
  - 不同阈值下的表现

运行方式:
  python model_comparison.py
"""

import os
import time
import json
import warnings

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression as LR
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    roc_auc_score, average_precision_score,
    precision_score, recall_score, f1_score,
    confusion_matrix,
)
import joblib

import lightgbm as lgb
import xgboost as xgb

from config import (
    WAREHOUSE_DIR, MODEL_DIR,
    NUMERIC_FEATURES, CATEGORICAL_FEATURES,
    ID_COLUMN, LABEL_COLUMN,
    IQR_MULTIPLIER, AMOUNT_MIN, AMOUNT_MAX_CAP,
    RANDOM_SEED,
    TRAIN_SPLIT_RATIO,
    CV_NUM_FOLDS,
    PROBABILITY_THRESHOLD,
)

warnings.filterwarnings("ignore")


# =============================================================================
# 数据加载 & 清洗（与 train_model.py 完全一致）
# =============================================================================

def load_and_clean_data() -> pd.DataFrame:
    """读取 Iceberg 表 → 数据清洗 → 返回干净 DataFrame"""
    print("=" * 60)
    print("  数据加载 & 清洗")
    print("=" * 60)

    # 读取
    data_dir = os.path.join(WAREHOUSE_DIR, "demo", "fraud_transactions", "data")
    parquet_files = [f for f in os.listdir(data_dir) if f.endswith(".parquet")]
    df = pd.read_parquet(data_dir)
    print(f"[data] 读取: {len(df):,} 行, {len(df.columns)} 列")

    # 去重
    df = df.drop_duplicates(subset=[ID_COLUMN], keep="first")

    # 缺失值填充
    for col in NUMERIC_FEATURES:
        if df[col].isna().any():
            df[col] = df[col].fillna(df[col].median())
    for col in CATEGORICAL_FEATURES:
        df[col] = df[col].fillna("Unknown")

    # 异常值过滤
    df = df[(df["amount"] >= AMOUNT_MIN) & (df["amount"] <= AMOUNT_MAX_CAP)]
    q1, q3 = df["amount"].quantile(0.25), df["amount"].quantile(0.75)
    iqr = q3 - q1
    df = df[(df["amount"] >= q1 - IQR_MULTIPLIER * iqr) & (df["amount"] <= q3 + IQR_MULTIPLIER * iqr)]

    print(f"[data] 清洗后: {len(df):,} 行")
    pos = (df[LABEL_COLUMN] == 1).sum()
    print(f"[data] 欺诈: {pos:,} ({pos/len(df)*100:.2f}%), 正常: {len(df)-pos:,}")
    print()

    return df


# =============================================================================
# 模型定义
# =============================================================================

def build_models():
    """构建四个待对比的模型"""
    models = {
        "RandomForest": RandomForestClassifier(
            n_estimators=100,
            max_depth=12,
            min_samples_leaf=5,
            class_weight="balanced",
            random_state=RANDOM_SEED,
            n_jobs=-1,
        ),

        "LightGBM": lgb.LGBMClassifier(
            n_estimators=100,
            max_depth=8,
            num_leaves=31,
            learning_rate=0.05,
            scale_pos_weight=100,   # 处理不平衡：正常/欺诈 ≈ 100
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=RANDOM_SEED,
            verbose=-1,
            n_jobs=-1,
        ),

        "XGBoost": xgb.XGBClassifier(

            n_estimators=100,
            max_depth=8,
            learning_rate=0.05,
            scale_pos_weight=100,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=RANDOM_SEED,
            eval_metric="logloss",
            verbosity=0,
            n_jobs=-1,
        ),

        "LogisticRegression": LR(
            C=1.0,
            class_weight="balanced",
            max_iter=1000,
            random_state=RANDOM_SEED,
            n_jobs=-1,
        ),
    }

    # 每个模型的超参数网格
    param_grids = {
        "RandomForest": {
            "classifier__n_estimators": [50, 100],
            "classifier__max_depth": [8, 12],
            "classifier__min_samples_leaf": [5, 10],
        },
        "LightGBM": {
            "classifier__n_estimators": [50, 100],
            "classifier__max_depth": [6, 10],
            "classifier__num_leaves": [15, 31],
        },
        "XGBoost": {
            "classifier__n_estimators": [50, 100],
            "classifier__max_depth": [6, 10],
            "classifier__learning_rate": [0.05, 0.1],
        },
        "LogisticRegression": {
            "classifier__C": [0.1, 1.0, 10.0],
        },
    }

    return models, param_grids


# =============================================================================
# 训练 & 评估
# =============================================================================

def train_and_eval(name, clf, param_grid, X_train, X_test, y_train, y_test):
    """
    对单个模型执行: 训练 → CV 调参 → 评估 → 返回指标
    """
    print(f"\n{'─' * 60}")
    print(f"  [{name}]")
    print(f"{'─' * 60}")

    # --- 预处理（统一 OneHotEncoder，保证公平对比） ---
    preprocessor = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", drop="first", sparse_output=False),
         CATEGORICAL_FEATURES),
        ("num", StandardScaler(), NUMERIC_FEATURES),
    ])

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", clf),
    ])

    # --- CV 调参 ---
    cv = StratifiedKFold(n_splits=CV_NUM_FOLDS, shuffle=True, random_state=RANDOM_SEED)

    grid = GridSearchCV(
        pipeline, param_grid=param_grid, cv=cv,
        scoring="roc_auc", n_jobs=-1, verbose=0,
    )

    t0 = time.time()
    grid.fit(X_train, y_train)
    train_time = time.time() - t0

    y_pred = grid.predict(X_test)
    y_prob = grid.predict_proba(X_test)[:, 1]

    # --- 指标 ---
    auc_roc = roc_auc_score(y_test, y_prob)
    auc_pr = average_precision_score(y_test, y_prob)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)

    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0

    # 模型大小
    tmp_path = os.path.join(MODEL_DIR, f"_tmp_{name}.pkl")
    joblib.dump(grid.best_estimator_, tmp_path)
    model_size_kb = os.path.getsize(tmp_path) / 1024
    os.remove(tmp_path)

    # 打印
    print(f"  训练耗时:   {train_time:.2f}s")
    print(f"  AUC-ROC:    {auc_roc:.6f}")
    print(f"  AUC-PR:     {auc_pr:.6f}")
    print(f"  Precision:  {precision:.6f}")
    print(f"  Recall:     {recall:.6f}  <-- 核心")
    print(f"  F1 Score:   {f1:.6f}")
    print(f"  FPR:        {fpr:.6f}  (误报)")
    print(f"  FNR:        {fnr:.6f}  (漏报)")
    print(f"  混淆矩阵:    TP={tp}, FP={fp}, TN={tn}, FN={fn}")
    print(f"  模型大小:   {model_size_kb:.1f} KB")
    print(f"  最佳参数:   {grid.best_params_}")

    return {
        "name": name,
        "train_time_s": train_time,
        "auc_roc": auc_roc,
        "auc_pr": auc_pr,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "fpr": fpr,
        "fnr": fnr,
        "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
        "model_size_kb": model_size_kb,
        "best_params": {k: str(v) for k, v in grid.best_params_.items()},
        "best_cv_score": grid.best_score_,
    }


# =============================================================================
# 结果汇总
# =============================================================================

def print_summary(results: list):
    """打印对比表格"""
    print("\n\n")
    print("=" * 80)
    print("  四模型对比实验结果汇总")
    print("=" * 80)

    # 排序：按 Recall 降序
    results_sorted = sorted(results, key=lambda r: -r["recall"])

    # 表头
    print(f"\n{'模型':<22} {'耗时':>6} {'AUC-ROC':>9} {'AUC-PR':>9} "
          f"{'Precision':>9} {'Recall':>9} {'F1':>9} {'FNR':>9} {'模型大小':>10}")
    print("-" * 96)

    for r in results_sorted:
        print(f"{r['name']:<22} {r['train_time_s']:5.1f}s {r['auc_roc']:9.4f} {r['auc_pr']:9.4f} "
              f"{r['precision']:9.4f} {r['recall']:9.4f} {r['f1']:9.4f} "
              f"{r['fnr']:9.4f} {r['model_size_kb']:7.1f} KB")

    print("-" * 96)

    # 推荐
    print(f"\n{'─' * 60}")
    print("  推荐结论")
    print(f"{'─' * 60}")

    best_recall = max(r["recall"] for r in results)
    best_auc = max(r["auc_roc"] for r in results)
    best_f1 = max(r["f1"] for r in results)
    fastest = min(r["train_time_s"] for r in results)

    recall_models = [r["name"] for r in results if r["recall"] == best_recall]
    print(f"  最高 Recall:  {best_recall:.4f} → {', '.join(recall_models)}")
    print(f"  最高 AUC:     {best_auc:.4f} → {[r['name'] for r in results if r['auc_roc'] == best_auc][0]}")
    print(f"  最高 F1:      {best_f1:.4f} → {[r['name'] for r in results if r['f1'] == best_f1][0]}")
    print(f"  最快训练:     {fastest:.1f}s → {[r['name'] for r in results if r['train_time_s'] == fastest][0]}")

    # LightGBM vs RF 提升
    lgb_r = next(r for r in results if r["name"] == "LightGBM")
    rf_r = next(r for r in results if r["name"] == "RandomForest")
    lr_r = next(r for r in results if r["name"] == "LogisticRegression")

    print(f"\n  LightGBM vs RandomForest:")
    recall_lift = (lgb_r["recall"] - rf_r["recall"]) / max(rf_r["recall"], 0.001) * 100
    speed_lift = (rf_r["train_time_s"] - lgb_r["train_time_s"]) / max(rf_r["train_time_s"], 0.001) * 100
    print(f"    Recall 提升: {recall_lift:+.1f}%")
    print(f"    速度提升:    {speed_lift:+.1f}%")

    print(f"\n  LightGBM vs LogisticRegression (基线):")
    recall_lift_lr = (lgb_r["recall"] - lr_r["recall"]) / max(lr_r["recall"], 0.001) * 100
    auc_lift_lr = (lgb_r["auc_roc"] - lr_r["auc_roc"]) / max(lr_r["auc_roc"], 0.001) * 100
    print(f"    Recall 提升: {recall_lift_lr:+.1f}%")
    print(f"    AUC 提升:    {auc_lift_lr:+.1f}%")

    # 保存结果
    report_path = os.path.join(MODEL_DIR, "model_comparison.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False, default=str)
    print(f"\n  对比报告已保存: {report_path}")


# =============================================================================
# Main
# =============================================================================

def main():
    print("=" * 60)
    print("  四模型对比实验: RF vs LightGBM vs XGBoost vs LR")
    print("=" * 60)

    # 1. 数据加载
    df = load_and_clean_data()

    # 2. 分割
    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = df[LABEL_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=1 - TRAIN_SPLIT_RATIO,
        stratify=y, random_state=RANDOM_SEED,
    )
    print(f"[split] 训练集: {len(y_train):,} | 测试集: {len(y_test):,}")
    print(f"[split] 欺诈率: 训练 {y_train.mean()*100:.2f}% | 测试 {y_test.mean()*100:.2f}%")

    # 3. 模型定义
    models, param_grids = build_models()

    # 4. 逐个训练 + 评估
    results = []
    for name, clf in models.items():
        result = train_and_eval(
            name, clf, param_grids[name],
            X_train, X_test, y_train, y_test,
        )
        results.append(result)

    # 5. 汇总对比
    print_summary(results)


if __name__ == "__main__":
    main()
