"""
feature_merger.py — 特征合并器

将 Redis 中的全量特征 + 增量特征 + 当前交易数据 →
组装为模型推理所需的特征向量。
"""

import time
from typing import Dict, Optional
import numpy as np

from app_config.feature_config import (
    merge_features,
    EXPECTED_FEATURE_DIM,
    CATEGORY_FEATURES_REALTIME,
)


class FeatureMerger:
    """特征合并器：在线特征 + 实时交易 → 推理向量"""

    def __init__(self, redis_store=None):
        self.redis_store = redis_store
        self._default_static = {
            "age": "40",
            "income": "50000.0",
            "credit_score": "650",
            "tenure_days": "365",
            "card_age": "180",
            "prev_fraud": "0",
        }
        self._default_agg = {
            "avg_amount": "50.0",
            "max_amount": "100.0",
            "txn_count": "1",
            "night_ratio": "0.1",
            "uniq_merchants": "1",
            "today_cnt": "0",
            "today_total_amt": "0",
            "today_max_amt": "0",
            "last_ts": "0",
            "time_since_last": "3600",
        }

    def build_feature_vector(self, txn: dict) -> np.ndarray:
        """
        构建单笔交易的特征向量

        Flow:
          1. 从 Redis 读取静态画像
          2. 从 Redis 读取 24h 聚合 + 增量
          3. 合并为推理向量
        """
        user_id = str(txn.get("customer_id", txn.get("transaction_id", "unknown")))

        # Redis 查找
        static = self._default_static
        agg = self._default_agg

        if self.redis_store:
            try:
                profile = self.redis_store.get_user_profile(user_id)
                daily = self.redis_store.get_daily_agg(user_id)
                if profile:
                    static = profile
                if daily:
                    agg = daily
            except Exception:
                pass  # Redis 不可用时用默认值

        # 计算派生特征
        try:
            last_ts = float(agg.get("last_ts", "0"))
            time_since_last = time.time() - last_ts if last_ts > 0 else 3600
        except (ValueError, TypeError):
            time_since_last = 3600

        agg_with_derived = {**agg, "time_since_last": str(time_since_last)}

        return merge_features(static, agg_with_derived, agg_with_derived, txn)

    def build_batch_vectors(self, txns: list) -> np.ndarray:
        """批量构建特征向量"""
        vectors = [self.build_feature_vector(t) for t in txns]
        return np.array(vectors)