"""
mlflow_registry.py — MLflow 模型注册中心

职责:
  1. 注册训练好的模型
  2. 对比新旧模型, 决定是否 promote
  3. 管理模型生命周期 (Staging → Production → Archived)
"""

import os
import time
import json

try:
    import mlflow
    HAS_MLFLOW = True
except ImportError:
    HAS_MLFLOW = False

from app_config.streaming_config import (
    MLFLOW_TRACKING_URI, MLFLOW_EXPERIMENT_NAME, MLFLOW_MODEL_NAME,
)
from config import MODEL_DIR


class ModelRegistry:
    """
    模型注册中心
    - 生产环境: MLflow Tracking Server
    - 本地 Demo: 文件系统 + JSON 元数据
    """

    def __init__(self, redis_store=None):
        self.redis_store = redis_store
        self.models_dir = os.path.join(MODEL_DIR, "registry")
        os.makedirs(self.models_dir, exist_ok=True)

        if HAS_MLFLOW:
            mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
            mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)

    def register_model(self, model, metrics: dict, model_name: str = None) -> str:
        """
        注册新模型版本

        Args:
            model: 训练好的 sklearn Pipeline / GridSearchCV
            metrics: 评估指标 {"auc_roc": ..., "recall": ..., "precision": ..., "f1": ...}
            model_name: 模型名称

        Returns:
            model_uri: 模型 URI
        """
        if model_name is None:
            model_name = MLFLOW_MODEL_NAME

        version = int(time.time())
        model_version = f"{model_name}_v{version}"

        # 保存模型
        import joblib
        model_path = os.path.join(self.models_dir, f"{model_version}.pkl")
        joblib.dump(model, model_path)

        # 保存元数据
        meta = {
            "model_name": model_name,
            "version": version,
            "model_version": model_version,
            "metrics": metrics,
            "created_at": time.time(),
            "model_size_kb": os.path.getsize(model_path) / 1024,
        }
        meta_path = os.path.join(self.models_dir, f"{model_version}.json")
        with open(meta_path, "w") as f:
            json.dump(meta, f, indent=2)

        print(f"[registry] 模型已注册: {model_version}")
        print(f"[registry]   指标: AUC={metrics['auc_roc']:.4f}, "
              f"Recall={metrics['recall']:.4f}, F1={metrics['f1']:.4f}")

        return model_path

    def evaluate_promotion(self, new_metrics: dict,
                           current_metrics: dict = None) -> tuple:
        """
        评估是否应将新模型上线

        决策规则:
          1. 如果没有当前模型 → 直接 promote
          2. Recall >= 当前模型 Recall
          3. Precision 不低于当前 Precision 的 95%

        Returns:
            (should_promote: bool, reason: str)
        """
        if current_metrics is None:
            return True, "首个模型, 直接上线"

        recall_new = new_metrics.get("recall", 0)
        recall_old = current_metrics.get("recall", 0)
        precision_new = new_metrics.get("precision", 0)
        precision_old = current_metrics.get("precision", 0)

        if recall_new < recall_old:
            return False, (f"Recall 下降: {recall_new:.4f} < {recall_old:.4f}")

        if precision_new < precision_old * 0.95:
            return False, (f"Precision 下降超 5%: {precision_new:.4f} < {precision_old:.4f}")

        return True, (f"达标: Recall {recall_new:.4f} >= {recall_old:.4f}, "
                      f"Precision {precision_new:.4f} >= {precision_old*0.95:.4f}")

    def promote_to_production(self, model_path: str, metrics: dict):
        """
        将模型提升为生产版本

        1. 更新 Redis model:current
        2. 复制模型到生产目录
        3. 更新 metadata
        """
        prod_model_path = os.path.join(MODEL_DIR, "fraud_rf_model.pkl")
        import shutil
        shutil.copy(model_path, prod_model_path)
        print(f"[registry] 模型已提升到生产: {prod_model_path}")

        if self.redis_store:
            self.redis_store.set_current_model(model_path, metrics)
            print(f"[registry] Redis 模型版本已更新")

    def get_current_metrics(self) -> dict:
        """获取当前生产模型的指标"""
        report_path = os.path.join(MODEL_DIR, "evaluation_report.json")
        if os.path.exists(report_path):
            with open(report_path, "r") as f:
                return json.load(f)
        return {}

    def list_models(self) -> list:
        """列出所有已注册的模型"""
        models = []
        for f in sorted(os.listdir(self.models_dir)):
            if f.endswith(".json"):
                with open(os.path.join(self.models_dir, f), "r") as fp:
                    models.append(json.load(fp))
        return models