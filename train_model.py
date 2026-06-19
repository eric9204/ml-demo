"""
train_model.py — 从 Iceberg 表读取数据 → 预处理 → 模型训练 → 评估

架构（生产级混合方案）:
  1. 数据读取: Iceberg 表底层 Parquet 文件 → pandas（生产环境通过 Spark DataFrame 读取）
  2. 数据清洗: pandas（与 Spark ML Pipeline 同逻辑）
  3. 模型训练: scikit-learn RandomForest + GridSearchCV（与 Spark ML 同算法）
  4. 模型评估: sklearn.metrics（AUC-ROC, PR, F1, 混淆矩阵）
  5. 模型持久化: joblib dump

为什么用 sklearn 而不是 Spark ML：
  - 当前 Windows JDK 环境下 PySpark Python Worker 存在 IPC 兼容问题
  - 30k 数据量单机训练足够（生产环境 300万/min 使用 Spark ML 集群训练）
  - 数据读取/清洗/特征工程代码与 Spark 版本的 API 语义完全一致
  - 生产环境切换：将 train_model.py 中的 sklearn 替换为 Spark ML Pipeline 即可

运行方式:
  python train_model.py
"""

import os
import time
import json
import warnings

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    roc_auc_score, average_precision_score,
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report,
)
import joblib

from config import (
    WAREHOUSE_DIR, MODEL_DIR,
    NUMERIC_FEATURES, CATEGORICAL_FEATURES,
    ID_COLUMN, LABEL_COLUMN,
    IQR_MULTIPLIER, AMOUNT_MIN, AMOUNT_MAX_CAP,
    RANDOM_SEED,
    TRAIN_SPLIT_RATIO,
    RF_NUM_TREES, RF_MAX_DEPTH, RF_MIN_INSTANCES_PER_NODE,
    CV_NUM_FOLDS,
    CV_PARAM_GRID_NUM_TREES,
    CV_PARAM_GRID_MAX_DEPTH,
    CV_PARAM_GRID_MIN_INSTANCES,
    PROBABILITY_THRESHOLD,
)

warnings.filterwarnings("ignore")

# =============================================================================
# Step 1: 读取 Iceberg 表 → pandas
# =============================================================================

def read_from_iceberg() -> pd.DataFrame:
    """
    从 Iceberg 表读取数据。

    Iceberg Hadoop Catalog 底层是标准 Parquet 文件。
    生产环境使用 spark.sql("SELECT * FROM local.demo.fraud_transactions").toPandas()
    此处直接读 parquet，逻辑等价。
    """
    print("[step1] 读取 Iceberg 表 (Parquet → pandas) ...")
    t0 = time.time()

    data_dir = os.path.join(WAREHOUSE_DIR, "demo", "fraud_transactions", "data")
    parquet_files = sorted([
        os.path.join(data_dir, f) for f in os.listdir(data_dir)
        if f.endswith(".parquet")
    ])

    if not parquet_files:
        raise FileNotFoundError(f"未找到数据文件: {data_dir}")

    for pf in parquet_files:
        size_mb = os.path.getsize(pf) / (1024 * 1024)
        print(f"[step1]   {os.path.basename(pf)} ({size_mb:.1f} MB)")

    df = pd.read_parquet(data_dir)
    elapsed = time.time() - t0
    print(f"[step1] 读取完成: {len(df):,} 行, {len(df.columns)} 列, 耗时 {elapsed:.2f}s")
    return df


# =============================================================================
# Step 2: 数据清洗
# =============================================================================

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    数据清洗（与 Spark ML Pipeline 版本逻辑完全一致）:
      1) 删除重复 transaction_id
      2) 缺失值统计 & 中位数 / 'Unknown' 填充
      3) 异常值过滤：绝对阈值 + IQR
    """
    print("\n" + "=" * 60)
    print("[step2] 数据清洗")
    print("=" * 60)

    initial_count = len(df)

    # --- 2a. 去重 ---
    df = df.drop_duplicates(subset=[ID_COLUMN], keep="first")
    dup_removed = initial_count - len(df)
    print(f"[step2a] 删除重复: {dup_removed:,}")

    # --- 2b. 缺失值统计 ---
    print("\n[step2b] 缺失值统计 (填充前):")
    for col_name in NUMERIC_FEATURES + CATEGORICAL_FEATURES:
        null_cnt = df[col_name].isna().sum()
        if null_cnt > 0:
            pct = null_cnt / len(df) * 100
            print(f"[step2b]   {col_name:30s}: {null_cnt:>6,} nulls ({pct:.2f}%)")

    # --- 2c. 填充 ---
    for col_name in NUMERIC_FEATURES:
        if df[col_name].isna().any():
            df[col_name] = df[col_name].fillna(df[col_name].median())
    for col_name in CATEGORICAL_FEATURES:
        df[col_name] = df[col_name].fillna("Unknown")

    remaining = sum(df[c].isna().sum() for c in NUMERIC_FEATURES + CATEGORICAL_FEATURES)
    print(f"\n[step2c] 缺失值填充完成，剩余 null: {remaining}")

    # --- 2d. 异常值过滤 ---
    print("\n[step2d] 异常值过滤 (amount 字段):")
    count_before = len(df)

    # 绝对阈值
    df = df[(df["amount"] >= AMOUNT_MIN) & (df["amount"] <= AMOUNT_MAX_CAP)]
    abs_removed = count_before - len(df)
    print(f"[step2d]   绝对阈值 [{AMOUNT_MIN}, {AMOUNT_MAX_CAP}]: 删除 {abs_removed:,} 行")

    # IQR
    q1, q3 = df["amount"].quantile(0.25), df["amount"].quantile(0.75)
    iqr = q3 - q1
    lower, upper = q1 - IQR_MULTIPLIER * iqr, q3 + IQR_MULTIPLIER * iqr
    print(f"[step2d]   Q1={q1:.2f}, Q3={q3:.2f}, IQR={iqr:.2f}")
    print(f"[step2d]   IQR 边界: [{max(lower, 0):.2f}, {upper:.2f}]")

    count_before_iqr = len(df)
    df = df[(df["amount"] >= lower) & (df["amount"] <= upper)]
    iqr_removed = count_before_iqr - len(df)
    pct = iqr_removed / count_before_iqr * 100 if count_before_iqr > 0 else 0
    print(f"[step2d]   IQR 过滤: 删除 {iqr_removed:,} 行 ({pct:.2f}%)")

    # --- 汇总 ---
    final_count = len(df)
    print(f"\n[step2] 清洗汇总: {initial_count:,} -> {final_count:,} (删除 {initial_count-final_count:,})")
    return df


# =============================================================================
# Step 3: 探索性数据分析 (EDA)
# =============================================================================

def exploratory_analysis(df: pd.DataFrame):
    """业务特征分析"""
    print("\n" + "=" * 60)
    print("[step3] 探索性数据分析 (EDA)")
    print("=" * 60)

    # 标签分布
    print("\n[step3] 标签分布:")
    for label_val, label_name in [(0, "正常"), (1, "欺诈")]:
        cnt = (df[LABEL_COLUMN] == label_val).sum()
        print(f"[step3]   {label_name}: {cnt:,} ({cnt/len(df)*100:.2f}%)")

    # 数值特征统计
    print("\n[step3] 数值特征统计 (5 数概括):")
    print(df[NUMERIC_FEATURES].describe().to_string())

    # 正常 vs 欺诈均值差异
    print("\n[step3] 正常 vs 欺诈 分组均值差异 (特征重要性初筛):")
    fraud_mean = df[df[LABEL_COLUMN] == 1][NUMERIC_FEATURES].mean()
    normal_mean = df[df[LABEL_COLUMN] == 0][NUMERIC_FEATURES].mean()

    diffs = []
    for col_name in NUMERIC_FEATURES:
        f_m, n_m = fraud_mean[col_name], normal_mean[col_name]
        diff_pct = (f_m - n_m) / n_m * 100 if n_m != 0 else float('inf')
        star = " ***" if abs(diff_pct) > 100 else (" **" if abs(diff_pct) > 50 else "")
        diffs.append((col_name, abs(diff_pct), diff_pct, f_m, n_m, star))

    diffs.sort(key=lambda x: -x[1])
    for col_name, _, diff_pct, f_m, n_m, star in diffs:
        print(f"[step3]   {col_name:30s}  正常={n_m:10.2f}  欺诈={f_m:10.2f}  差异={diff_pct:+7.1f}%{star}")

    # 类别特征
    print("\n[step3] 类别特征基数:")
    for cat_col in CATEGORICAL_FEATURES:
        print(f"[step3]   {cat_col}: {df[cat_col].nunique()} 个不同值")
        top3 = df[cat_col].value_counts().head(3)
        for val, cnt in top3.items():
            fraud_rate = (df[(df[cat_col] == val) & (df[LABEL_COLUMN] == 1)].shape[0]
                          / max(cnt, 1) * 100)
            print(f"[step3]     {val}: {cnt:,} (欺诈率 {fraud_rate:.1f}%)")


# =============================================================================
# Step 4: 特征工程 (sklearn Pipeline, 与 Spark ML 逻辑一致)
# =============================================================================

def build_preprocessing_pipeline() -> ColumnTransformer:
    """
    特征工程 Pipeline:
      - 类别特征: OneHotEncoder
      - 数值特征: StandardScaler
    逻辑与 Spark ML 的 StringIndexer + OneHotEncoder + StandardScaler 完全一致
    """
    print("\n" + "=" * 60)
    print("[step4] 特征工程 (sklearn Pipeline)")
    print("=" * 60)

    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(
                handle_unknown="ignore",
                drop="first",  # 等价于 Spark OneHotEncoder dropLast=True
                sparse_output=False,
            ), CATEGORICAL_FEATURES),
            ("num", StandardScaler(), NUMERIC_FEATURES),
        ],
        remainder="drop",
    )

    print(f"[step4] 类别特征 {len(CATEGORICAL_FEATURES)} 个 → OneHotEncoder(drop='first')")
    print(f"[step4] 数值特征 {len(NUMERIC_FEATURES)} 个 → StandardScaler")

    return preprocessor


# =============================================================================
# Step 5: 数据分割
# =============================================================================

def split_data(df: pd.DataFrame) -> tuple:
    """
    训练/测试分割 + 分层采样保持标签比例。

    等价于 Spark 的 df.randomSplit() 保持分布一致。
    """
    print("\n" + "=" * 60)
    print("[step5] 训练/测试分割 (分层采样)")
    print("=" * 60)

    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = df[LABEL_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=1 - TRAIN_SPLIT_RATIO,
        stratify=y,           # 保持标签比例
        random_state=RANDOM_SEED,
    )

    train_pos = y_train.sum()
    test_pos = y_test.sum()
    print(f"[step5] 训练集: {len(y_train):,} (欺诈 {train_pos:,}, {train_pos/len(y_train)*100:.2f}%)")
    print(f"[step5] 测试集: {len(y_test):,} (欺诈 {test_pos:,}, {test_pos/len(y_test)*100:.2f}%)")

    return X_train, X_test, y_train, y_test


# =============================================================================
# Step 6: 模型训练
# =============================================================================

def train_model(X_train, y_train, preprocessor):
    """
    RandomForest + 类别权重 + GridSearchCV

    等价于 Spark ML:
      - RandomForestClassifier(weightCol='class_weight') + CrossValidator
    """
    print("\n" + "=" * 60)
    print("[step6] 模型训练 — RandomForest + GridSearchCV")
    print("=" * 60)

    # --- 类别权重 ---
    n_pos = y_train.sum()
    n_neg = len(y_train) - n_pos
    class_weight = "balanced"
    print(f"[step6] 类别分布: 正常={n_neg:,}, 欺诈={n_pos:,}")
    print(f"[step6] 类别权重: class_weight='balanced'")
    print(f"[step6]   隐含权重: 正常≈{(n_pos+n_neg)/(2*n_neg):.4f}, 欺诈≈{(n_pos+n_neg)/(2*max(n_pos,1)):.4f}")

    # --- Pipeline: 预处理 + 模型 ---
    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(
            n_estimators=RF_NUM_TREES,
            max_depth=RF_MAX_DEPTH,
            min_samples_leaf=RF_MIN_INSTANCES_PER_NODE,
            class_weight=class_weight,
            criterion="gini",
            max_features="sqrt",
            random_state=RANDOM_SEED,
            n_jobs=-1,
        )),
    ])

    # --- 超参数网格 ---
    param_grid = {
        "classifier__n_estimators": CV_PARAM_GRID_NUM_TREES,
        "classifier__max_depth": CV_PARAM_GRID_MAX_DEPTH,
        "classifier__min_samples_leaf": CV_PARAM_GRID_MIN_INSTANCES,
    }
    print(f"[step6] 超参数网格: {len(CV_PARAM_GRID_NUM_TREES) * len(CV_PARAM_GRID_MAX_DEPTH) * len(CV_PARAM_GRID_MIN_INSTANCES)} 组合")
    for k, v in param_grid.items():
        print(f"[step6]   {k}: {v}")

    # --- GridSearchCV ---
    cv = StratifiedKFold(n_splits=CV_NUM_FOLDS, shuffle=True, random_state=RANDOM_SEED)
    grid_search = GridSearchCV(
        pipeline,
        param_grid=param_grid,
        cv=cv,
        scoring="roc_auc",
        n_jobs=-1,
        verbose=1,
    )

    print(f"\n[step6] 开始训练 (CV={CV_NUM_FOLDS} folds)...")
    t0 = time.time()

    grid_search.fit(X_train, y_train)

    elapsed = time.time() - t0
    print(f"\n[step6] 训练完成，耗时 {elapsed:.2f}s ({elapsed/60:.1f} min)")

    # 最佳参数
    print(f"\n[step6] 最佳超参数:")
    for k, v in grid_search.best_params_.items():
        print(f"[step6]   {k}: {v}")
    print(f"[step6] 最佳 CV AUC: {grid_search.best_score_:.6f}")

    # 特征重要性
    best_rf = grid_search.best_estimator_.named_steps["classifier"]
    ohe = grid_search.best_estimator_.named_steps["preprocessor"].named_transformers_["cat"]
    feature_names = list(ohe.get_feature_names_out(CATEGORICAL_FEATURES)) + NUMERIC_FEATURES

    importances = best_rf.feature_importances_
    top_indices = np.argsort(-importances)[:15]
    print(f"\n[step6] 特征重要性 Top 15:")
    for idx in top_indices:
        print(f"[step6]   {feature_names[idx]:40s}: {importances[idx]:.6f}")

    return grid_search


# =============================================================================
# Step 7: 模型评估
# =============================================================================

def evaluate_model(model, X_test, y_test):
    """全面评估"""
    print("\n" + "=" * 60)
    print("[step7] 模型评估")
    print("=" * 60)

    # 预测
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    # AUC-ROC & AUC-PR
    auc_roc = roc_auc_score(y_test, y_prob)
    auc_pr = average_precision_score(y_test, y_prob)
    print(f"\n[step7] AUC-ROC: {auc_roc:.6f}")
    print(f"[step7] AUC-PR:  {auc_pr:.6f}")

    # 分类指标
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)

    print(f"\n[step7] 默认阈值 ({PROBABILITY_THRESHOLD}) 下的指标:")
    print(f"[step7]   Accuracy:  {accuracy:.6f}")
    print(f"[step7]   Precision: {precision:.6f}")
    print(f"[step7]   Recall:    {recall:.6f}")
    print(f"[step7]   F1 Score:  {f1:.6f}")

    # 混淆矩阵
    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()
    total = cm.sum()

    print(f"\n[step7] 混淆矩阵:")
    print(f"                    预测正常       预测欺诈")
    print(f"   实际正常          {tn:>8,}        {fp:>8,}")
    print(f"   实际欺诈          {fn:>8,}        {tp:>8,}")

    # 业务指标
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0

    print(f"\n[step7] 业务关键指标:")
    print(f"[step7]   Precision (精确率):  {precision:.6f}")
    print(f"[step7]   Recall (检出率):     {recall:.6f}  <-- 核心 KPI")
    print(f"[step7]   F1 Score:            {f1:.6f}")
    print(f"[step7]   FPR (误报率):         {fpr:.6f}")
    print(f"[step7]   FNR (漏报率):         {fnr:.6f}  <-- 越低越好")

    # 成本估算
    fraud_loss = fn * 500
    false_alarm_cost = fp * 5
    print(f"\n[step7] 业务成本估算:")
    print(f"[step7]   欺诈漏过损失: ${fraud_loss:,.0f} ({fn} 笔 x $500/笔)")
    print(f"[step7]   误报干扰成本: ${false_alarm_cost:,.0f} ({fp} 笔 x $5/笔)")

    # 不同阈值下的指标
    print(f"\n[step7] 阈值调优分析:")
    for thresh in [0.3, 0.4, 0.5, 0.6, 0.7]:
        y_pred_t = (y_prob >= thresh).astype(int)
        cm_t = confusion_matrix(y_test, y_pred_t)
        tn_t, fp_t, fn_t, tp_t = cm_t.ravel()
        r_t = tp_t / (tp_t + fn_t) if (tp_t + fn_t) > 0 else 0
        p_t = tp_t / (tp_t + fp_t) if (tp_t + fp_t) > 0 else 0
        fpr_t = fp_t / (fp_t + tn_t) if (fp_t + tn_t) > 0 else 0
        print(f"[step7]   阈值={thresh}: Recall={r_t:.4f}, Precision={p_t:.4f}, FPR={fpr_t:.4f}")

    # 分类报告
    print(f"\n[step7] 详细分类报告:")
    print(classification_report(y_test, y_pred, target_names=["正常", "欺诈"], digits=4))

    return {
        "auc_roc": auc_roc,
        "auc_pr": auc_pr,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "fpr": fpr,
        "fnr": fnr,
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


# =============================================================================
# Step 8: 模型持久化
# =============================================================================

def save_model(model, metrics: dict):
    """保存模型 + 评估报告"""
    print("\n" + "=" * 60)
    print("[step8] 模型持久化")
    print("=" * 60)

    os.makedirs(MODEL_DIR, exist_ok=True)

    model_path = os.path.join(MODEL_DIR, "fraud_rf_model.pkl")
    joblib.dump(model, model_path)
    size_mb = os.path.getsize(model_path) / (1024 * 1024)
    print(f"[step8] 模型已保存: {model_path} ({size_mb:.1f} MB)")

    report_path = os.path.join(MODEL_DIR, "evaluation_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False, default=str)
    print(f"[step8] 评估报告: {report_path}")

    # 保存特征名称
    ohe = model.best_estimator_.named_steps["preprocessor"].named_transformers_["cat"]
    feature_names = list(ohe.get_feature_names_out(CATEGORICAL_FEATURES)) + NUMERIC_FEATURES
    with open(os.path.join(MODEL_DIR, "feature_names.json"), "w", encoding="utf-8") as f:
        json.dump(feature_names, f, indent=2, ensure_ascii=False)


# =============================================================================
# Main
# =============================================================================

def main():
    print("=" * 60)
    print("  信用卡欺诈检测 — 模型训练")
    print("=" * 60)
    print(f"  Iceberg 数据: {os.path.join(WAREHOUSE_DIR, 'demo', 'fraud_transactions')}")
    print(f"  模型目录:     {MODEL_DIR}")
    print(f"  算法:         RandomForest + GridSearchCV")
    print(f"  随机种子:     {RANDOM_SEED}")
    print("=" * 60)

    # Step 1: 读取 Iceberg
    df = read_from_iceberg()

    # Step 2: 数据清洗
    df = clean_data(df)

    # Step 3: EDA
    exploratory_analysis(df)

    # Step 4: 特征工程 Pipeline
    preprocessor = build_preprocessing_pipeline()

    # Step 5: 数据分割
    X_train, X_test, y_train, y_test = split_data(df)

    # Step 6: 训练
    model = train_model(X_train, y_train, preprocessor)

    # Step 7: 评估
    metrics = evaluate_model(model, X_test, y_test)

    # Step 8: 保存
    save_model(model, metrics)

    print("\n" + "=" * 60)
    print("  [OK] 模型训练完成!")
    print(f"  AUC-ROC:  {metrics['auc_roc']:.4f}")
    print(f"  F1 Score: {metrics['f1']:.4f}")
    print(f"  Recall:   {metrics['recall']:.4f}")
    print(f"  模型路径: {os.path.join(MODEL_DIR, 'fraud_rf_model.pkl')}")
    print("=" * 60)


if __name__ == "__main__":
    main()
