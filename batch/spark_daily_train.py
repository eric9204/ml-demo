"""
spark_daily_train.py — 每日模型训练流水线 (T+1 Batch Pipeline)

═══════════════════════════════════════════════════════════════
为什么需要每日重训?
═══════════════════════════════════════════════════════════════
  欺诈模式在不断演变:
    - 欺诈分子会改变策略, 昨天的模型可能不适应今天的新欺诈模式
    - 新的商户、新的设备类型出现, 需要模型学习新特征
    - 每日重训 + 评估 → 模型自动适应数据分布变化

  每日全流程:
    T日 23:59 → 数据截止
    T+1 01:00 → Airflow 触发每日训练 (本文档)
    T+1 03:00 → 新模型评估, 达标则上线
    T+1 04:00 → Flink 热加载新模型

═══════════════════════════════════════════════════════════════
五步流水线:
═══════════════════════════════════════════════════════════════
  Phase 1: 全量特征工程 (feature_engineering.FullFeatureEngineer)
           Iceberg → 用户画像 + 24h聚合 → Redis/Iceberg
  Phase 2: 模型训练 (train_model)
           读取全量特征 → OneHotEncoder + StandardScaler → RF/CV
  Phase 3: 模型评估 (evaluate)
           AUC-ROC / PR / Recall / Precision / F1 / 混淆矩阵
  Phase 4: 模型注册 (mlflow_registry.ModelRegistry)
           保存模型 + 指标到文件/MLflow
  Phase 5: 上线决策 (model_evaluator.ModelEvaluator)
           Recall >= 旧模型 AND Precision >= 旧模型*0.95 → PROMOTE

生产环境: Apache Airflow 调度, PySpark 在 YARN/K8s 集群执行
本地 Demo: Python 脚本, sklearn 替代 PySpark ML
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
    precision_score, recall_score, f1_score,
    confusion_matrix,
)
import joblib

from config import (
    WAREHOUSE_DIR, MODEL_DIR,
    NUMERIC_FEATURES, CATEGORICAL_FEATURES,
    ID_COLUMN, LABEL_COLUMN,
    IQR_MULTIPLIER, AMOUNT_MIN, AMOUNT_MAX_CAP,
    RANDOM_SEED,
    TRAIN_SPLIT_RATIO, CV_NUM_FOLDS,
)
from feature_store.iceberg_reader import IcebergReader
from feature_store.memory_store import MemoryFeatureStore
from batch.feature_engineering import FullFeatureEngineer
from batch.model_evaluator import ModelEvaluator
from model_serving.mlflow_registry import ModelRegistry
from model_serving.inference_engine import InferenceEngine

warnings.filterwarnings("ignore")


class DailyTrainingPipeline:
    """
    每日训练流水线

    生产环境:
      1. Airflow DAG 调度
      2. Spark 集群执行 compute_daily_features()
      3. Spark ML 执行 train_and_evaluate()
      4. MLflow Registry 管理模型版本
      5. Redis 更新 online 特征 + 模型指针
    """

    def __init__(self, store=None):
        self.store = store or MemoryFeatureStore()
        self.reader = IcebergReader()
        self.engineer = FullFeatureEngineer(store=self.store)
        self.registry = ModelRegistry(redis_store=self.store)
        self.evaluator = ModelEvaluator(registry=self.registry, store=self.store)
        self.engine = InferenceEngine()

    def load_and_clean(self) -> pd.DataFrame:
        """读取 Iceberg → 数据清洗"""
        print("[train] 加载数据 ...")
        df = self.reader.read_all()

        df = df.drop_duplicates(subset=[ID_COLUMN], keep="first")

        for col in NUMERIC_FEATURES:
            if df[col].isna().any():
                df[col] = df[col].fillna(df[col].median())
        for col in CATEGORICAL_FEATURES:
            df[col] = df[col].fillna("Unknown")

        df = df[(df["amount"] >= AMOUNT_MIN) & (df["amount"] <= AMOUNT_MAX_CAP)]
        q1, q3 = df["amount"].quantile(0.25), df["amount"].quantile(0.75)
        iqr = q3 - q1
        df = df[(df["amount"] >= q1 - IQR_MULTIPLIER * iqr) &
                (df["amount"] <= q3 + IQR_MULTIPLIER * iqr)]

        print(f"[train] 清洗后: {len(df):,} 行")
        return df

    def train_model(self, df: pd.DataFrame) -> tuple:
        """训练 RandomForest 模型"""
        print("[train] 开始训练 ...")

        X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
        y = df[LABEL_COLUMN]

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=1 - TRAIN_SPLIT_RATIO,
            stratify=y, random_state=RANDOM_SEED,
        )

        preprocessor = ColumnTransformer([
            ("cat", OneHotEncoder(handle_unknown="ignore", drop="first", sparse_output=False),
             CATEGORICAL_FEATURES),
            ("num", StandardScaler(), NUMERIC_FEATURES),
        ])

        pipeline = Pipeline([
            ("preprocessor", preprocessor),
            ("classifier", RandomForestClassifier(
                n_estimators=100, max_depth=12, min_samples_leaf=5,
                class_weight="balanced", random_state=RANDOM_SEED, n_jobs=-1,
            )),
        ])

        param_grid = {
            "classifier__n_estimators": [50, 100],
            "classifier__max_depth": [8, 12],
            "classifier__min_samples_leaf": [5, 10],
        }

        cv = StratifiedKFold(n_splits=CV_NUM_FOLDS, shuffle=True, random_state=RANDOM_SEED)
        grid = GridSearchCV(pipeline, param_grid=param_grid, cv=cv,
                            scoring="roc_auc", n_jobs=-1)

        t0 = time.time()
        grid.fit(X_train, y_train)
        elapsed = time.time() - t0
        print(f"[train] 训练完成: {elapsed:.2f}s")

        y_pred = grid.predict(X_test)
        y_prob = grid.predict_proba(X_test)[:, 1]

        return grid.best_estimator_, grid, y_test, y_pred, y_prob

    def evaluate(self, y_test, y_pred, y_prob) -> dict:
        """评估模型"""
        cm = confusion_matrix(y_test, y_pred)
        tn, fp, fn, tp = cm.ravel()

        return {
            "auc_roc": roc_auc_score(y_test, y_prob),
            "auc_pr": average_precision_score(y_test, y_prob),
            "accuracy": (tp + tn) / cm.sum(),
            "precision": precision_score(y_test, y_pred, zero_division=0),
            "recall": recall_score(y_test, y_pred, zero_division=0),
            "f1": f1_score(y_test, y_pred, zero_division=0),
            "fpr": fp / (fp + tn) if (fp + tn) > 0 else 0,
            "fnr": fn / (fn + tp) if (fn + tp) > 0 else 0,
            "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        }

    def run_daily(self):
        """执行每日完整流程"""
        print("=" * 60)
        print("  每日训练流水线 (Spark Daily Pipeline)")
        print("=" * 60)
        t_start = time.time()

        # Phase 1: 全量特征工程
        self.engineer.run_daily()

        # Phase 2: 模型训练
        df = self.load_and_clean()
        best_model, grid, y_test, y_pred, y_prob = self.train_model(df)

        # Phase 3: 评估
        metrics = self.evaluate(y_test, y_pred, y_prob)
        print(f"\n[train] 新模型 AUC={metrics['auc_roc']:.4f}, "
              f"Recall={metrics['recall']:.4f}, F1={metrics['f1']:.4f}")

        # Phase 4: 注册模型
        current_metrics = self.registry.get_current_metrics()
        model_path = self.registry.register_model(grid, metrics)

        # Phase 5: 上线决策
        decision = self.evaluator.evaluate_and_decide(metrics, current_metrics)

        if decision["promoted"]:
            self.registry.promote_to_production(model_path, metrics)

            # 热加载模型
            self.engine.load_model(
                os.path.join(MODEL_DIR, "fraud_rf_model.pkl")
            )

        # 保存评估报告
        report_path = os.path.join(MODEL_DIR, "evaluation_report.json")
        with open(report_path, "w") as f:
            json.dump(metrics, f, indent=2)

        elapsed = time.time() - t_start
        print(f"\n[train] 每日训练完成, 总耗时 {elapsed:.2f}s ({elapsed/60:.1f} min)")
        print(f"[train] 决策: {'PROMOTE' if decision['promoted'] else 'REJECT'}")
        print("=" * 60)

        return decision


def main():
    store = MemoryFeatureStore()
    pipeline = DailyTrainingPipeline(store=store)
    pipeline.run_daily()


if __name__ == "__main__":
    main()