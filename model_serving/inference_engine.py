"""
inference_engine.py — 统一模型推理引擎

═══════════════════════════════════════════════════════════════
核心设计: 单例模式 (Singleton) + 热更新 (Hot Reload)
═══════════════════════════════════════════════════════════════

为什么用单例?
  - 模型文件 1MB, 加载一次即可, 不需要每个线程/进程重复加载
  - 全局共享同一个模型实例, 节省内存

为什么需要热更新?
  - 传统做法: 停服务 → 换模型 → 重启 (空窗期 30s+)
  - 金融场景: 30s 空窗期可能导致数十笔欺诈漏过
  - 热更新: 后台加载新模型 → 原子替换指针 → 0ms 空窗期

热更新流程:
  1. Spark 每日训练完成 → 模型推送到 MLflow Registry
  2. Redis model:current 更新为新模型 URI
  3. Flink/Simulator 每 30s 检查 Redis model:current
  4. 发现变化 → 后台加载新模型 → 原子替换 self.model

阈值选择:
  0.5 是默认值, 实际生产应根据业务需求调整:
  - 降低阈值 (如 0.3): Recall ↑ (少漏报), Precision ↓ (多误报)
  - 提高阈值 (如 0.7): Precision ↑ (少误报), Recall ↓ (多漏报)
"""

import os
import time
import threading
import numpy as np

from app_config.streaming_config import MLFLOW_TRACKING_URI, MLFLOW_MODEL_NAME
from app_config.feature_config import EXPECTED_FEATURE_DIM


# 生产环境用 mlflow.pyfunc.load_model(), 本地 Demo 用 joblib
# try/except 的好处: 即使没装 mlflow, 本地 Demo 也能正常运行
try:
    import mlflow
    HAS_MLFLOW = True
except ImportError:
    HAS_MLFLOW = False

import joblib

from config import MODEL_DIR


class InferenceEngine:
    """
    模型推理引擎 (单例 + 热更新)

    用法:
      engine = InferenceEngine()           # 获取单例
      engine.load_model()                  # 加载模型
      result = engine.predict(features)    # 推理
      engine.check_and_reload(store)       # 检查更新

    线程安全: 使用 _lock 保护单例创建
    """

    _instance = None
    _lock = threading.Lock()

    def __new__(cls):
        # 单例实现: 如果实例不存在则创建, 否则返回已有实例
        if cls._instance is None:
            with cls._lock:   # 双重检查锁定 (Double-Checked Locking)
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
        return cls._instance

import os
import time
import threading
import numpy as np

from app_config.streaming_config import MLFLOW_TRACKING_URI, MLFLOW_MODEL_NAME
from app_config.feature_config import EXPECTED_FEATURE_DIM


# 生产环境用 mlflow.pyfunc.load_model(), 本地 Demo 用 joblib
try:
    import mlflow
    HAS_MLFLOW = True
except ImportError:
    HAS_MLFLOW = False

import joblib

from config import MODEL_DIR


class InferenceEngine:
    """
    模型推理引擎
    - 单例模式: 全局共享一个引擎实例
    - 热更新: 定期检查 Redis 中的模型版本, 自动加载新模型
    """

    _instance = None
    _lock = threading.Lock()

    def __new__(cls):
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self):
        if hasattr(self, "_initialized"):
            return
        self._initialized = True
        self.model = None
        self.model_version = None
        self.threshold = 0.5
        self.feature_names = []
        self._last_check_time = 0
        self._check_interval = 30  # 30 秒检查一次新模型

    def load_model(self, model_path: str = None):
        """加载模型"""
        if model_path is None:
            model_path = os.path.join(MODEL_DIR, "fraud_rf_model.pkl")

        print(f"[inference] 加载模型: {model_path}")
        self.model = joblib.load(model_path)
        self.model_version = os.path.getmtime(model_path)

        # 尝试加载特征名称
        feature_names_path = os.path.join(MODEL_DIR, "feature_names.json")
        if os.path.exists(feature_names_path):
            import json
            with open(feature_names_path, "r", encoding="utf-8") as f:
                self.feature_names = json.load(f)

        print(f"[inference] 模型已就绪, 特征维度={EXPECTED_FEATURE_DIM}")

    def predict(self, features: np.ndarray) -> dict:
        """
        单笔交易推理

        Args:
            features: 特征向量 (21 维)

        Returns:
            {
                "fraud_probability": float,     # 欺诈概率 [0, 1]
                "is_fraud": bool,               # 是否判定为欺诈
                "threshold": float,             # 当前阈值
            }
        """
        if self.model is None:
            raise RuntimeError("模型未加载")

        # 确保二维输入
        if features.ndim == 1:
            features = features.reshape(1, -1)

        fraud_prob = self.model.predict_proba(features)[0, 1]
        is_fraud = fraud_prob >= self.threshold

        return {
            "fraud_probability": float(fraud_prob),
            "is_fraud": bool(is_fraud),
            "threshold": self.threshold,
        }

    def check_and_reload(self, redis_store=None):
        """检查是否有新模型需要加载 (热更新)"""
        now = time.time()
        if now - self._last_check_time < self._check_interval:
            return False
        self._last_check_time = now

        if redis_store:
            model_uri = redis_store.get_current_model_uri()
            if model_uri and model_uri != str(self.model_version):
                print(f"[inference] 检测到新模型: {model_uri}")
                try:
                    # 生产环境从 MLflow 加载
                    if HAS_MLFLOW and model_uri.startswith("mlflow"):
                        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
                        self.model = mlflow.pyfunc.load_model(model_uri)
                    else:
                        self.load_model(model_uri)
                    self.model_version = model_uri
                    return True
                except Exception as e:
                    print(f"[inference] 模型热更新失败: {e}")
        return False

    def batch_predict(self, feature_batch: np.ndarray) -> list:
        """批量推理"""
        if self.model is None:
            raise RuntimeError("模型未加载")
        probs = self.model.predict_proba(feature_batch)[:, 1]
        return [
            {
                "fraud_probability": float(p),
                "is_fraud": bool(p >= self.threshold),
            }
            for p in probs
        ]